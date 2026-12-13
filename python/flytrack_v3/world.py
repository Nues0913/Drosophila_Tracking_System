"""Versioned V3 physics and sensors. Keep the historical V2 simulator immutable."""

from __future__ import annotations

import math
from functools import cache

import torch
from flytrack_v2.world import kernels, rng
from flytrack_v2.world.draws import PLUME_STREAM, HashDraws, V1Draws
from flytrack_v2.world.v1compat import V1CompatWorld
from torch import Tensor

from .circuit import WORLD_VERSION


class _HashDraws(HashDraws):
    def vision_noise(self, seeds, eye, event, size: int) -> Tensor:
        # Same keys as V2. Round after Box-Muller, when the value is finite.
        sub = 2 + torch.arange(size, device=seeds.device)
        z = rng.draw(seeds, (6, 7)[eye], event[:, None], sub, gaussian=True, fast=False)
        return z.float()


@cache
def _plume_kernel():
    """Use the frozen SplitMix64 helpers and double ft_normal in a V3-only kernel."""
    from torch.cuda import jiterator

    code = (
        kernels._HASH
        + """
template <typename T> void v3_plume_tick(T x, T y, T age, T seq, T seed, T tick,
    T wx, T wy, T dt, T sigma, T lifetime, T& ox, T& oy, T& oage, T& oseq) {
  ox = x; oy = y; oage = age; oseq = seq;
  if (tick >= T(0) && seq >= T(0)) {
    oage = age + dt;
    ox = x + wx * dt;
    oy = y + wy * dt;
    if (sigma != T(0)) {
      u64 key = ft_key4((u64)(long long)seed, PLUME_STREAM, (long long)tick, (long long)seq);
      u64 k = ft_mix(key + 0x9E3779B97F4A7C15ULL);
      ox = ox + sigma * ft_normal(ft_next(k, 0));
      oy = oy + sigma * ft_normal(ft_next(k, 1));
    }
    if (oage > lifetime) oseq = T(-1);
  }
}
"""
    )
    return jiterator._create_multi_output_jit_fn(
        code.replace("PLUME_STREAM", f"{PLUME_STREAM}LL"),
        num_outputs=4,
        dt=0.0,
        sigma=0.0,
        lifetime=0.0,
    )


class V3World(V1CompatWorld):
    world_version = WORLD_VERSION

    def _env_params(self, envs):
        # This hook runs after the wind overrides and before puff storage allocation.
        p = self.plume
        if p.emission_hz * p.integration_dt > 1:
            raise ValueError("emission_hz * integration_dt must be <= 1 per source")
        super()._env_params(envs)
        if isinstance(self.draws, HashDraws):
            self.draws = _HashDraws(self.draws.ranges)
        # Scenarios are fixed by row. Keep this index static during CUDA graph replays.
        self._noise_rows = torch.nonzero(self.noise["image_noise_std"] > 0).flatten()
        self._row_sources = self.is_conflict.long() + 1
        per_source = int(p.lifetime_s * p.emission_hz) + 3
        if self.wind is not None:
            per_source = min(per_source, self.wind.capacity)
        self._row_capacity = self._row_sources * per_source

    def _plume_tick(self, s, tick, target_xy):
        if not self.fused:
            return super()._plume_tick(s, tick, target_xy)
        p = self.plume
        s["tick"] = s["tick"] + tick.long()
        if self.wind is not None:
            self._wind_tick(s, tick)
        x, y, ages, seq = _plume_kernel()(
            s["puff_xy"][..., 0],
            s["puff_xy"][..., 1],
            s["puff_age"],
            s["puff_seq"].double(),
            s["seed"][:, None].double(),
            torch.where(tick, s["tick"], -1)[:, None].double(),
            s["wind"][:, 0, None],
            s["wind"][:, 1, None],
            dt=p.integration_dt,
            sigma=math.sqrt(2 * p.turbulent_diffusion_m2_s * p.integration_dt),
            lifetime=p.lifetime_s,
        )
        s["puff_seq"] = seq.long()
        self._emit(s, tick, target_xy, torch.stack((x, y), -1), ages)

    def _emit(self, s, tick, target_xy, centers, ages):
        """Each source emits at most once. Only conflict has a two-source ring."""
        credit = s["credit"] + tick.double() * (self.plume.emission_hz * self.plume.integration_dt)
        emit = tick & (credit + 1e-12 >= 1)
        s["credit"] = credit - emit.double()
        rows = self.env_index
        for j in range(self.sources):
            new = emit & (self._row_sources > j)
            seq = s["emitted"] + j
            slot = seq % self._row_capacity
            source = self.decoy if j else target_xy
            centers[rows, slot] = torch.where(new[:, None], source, centers[rows, slot])
            ages[rows, slot] = torch.where(new, 0.0, ages[rows, slot])
            s["puff_seq"][rows, slot] = torch.where(new, seq, s["puff_seq"][rows, slot])
        s["emitted"] = s["emitted"] + self._row_sources * emit.long()
        s["puff_xy"], s["puff_age"] = centers, ages

    def _occluded(self, time: Tensor) -> Tensor:
        # Match the clock's 1 ns event tolerance at both ends of the half-open
        # window, for camera samples, teacher labels and scoring alike.
        return super()._occluded(time + 1e-9)

    def _render_vision(self, s, rows=None):
        if not self._any_image_noise:
            return super()._render_vision(s, rows)
        index = self.env_index if rows is None else rows
        if not index.numel():
            return
        hidden = s["eye_blackout"][index]
        radius = (self.target_radius * s["visual_scale"][index, None]).expand(-1, 2)
        if self.occlusion_view == "hide_target":
            radius = torch.where(hidden, math.nan, radius)
        raw = self.retina.render_target(
            s["eye_pose"][index].to(self.dtype),
            s["wall_intensity"][index],
            s["eye_target"][index],
            radius,
            self.target_height,
            s["target_intensity"][index],
        )
        std = self.noise["brightness_std"][index, None]
        # Mask inactive draws before multiplication so zero never scales NaN or infinity.
        brightness = torch.where(std > 0, s["eye_brightness"][index], 0.0)
        factor = (1 + std * brightness).clamp_min(0).float()
        image = raw * factor[..., None]
        # On a partial reset, use global row numbers for the noise calculation.
        # A reset graph can select different rows on every replay. Only commit
        # the selected eyes, preserving other rows and held samples on dropout.
        if rows is not None:
            image = torch.zeros_like(s["vision"]).index_copy_(0, index, image)
        noisy = self._noise_rows
        std = self.noise["image_noise_std"][noisy, None]
        for eye in (0, 1):
            if isinstance(self.draws, V1Draws):
                # V1 parity draws store samples only for noisy rows by original row id.
                z = self.draws.vision_noise(
                    s["seed"], eye, s["eye_event"][:, eye], image.shape[-1]
                )[noisy]
            else:
                z = self.draws.vision_noise(
                    s["seed"][noisy], eye, s["eye_event"][noisy, eye], image.shape[-1]
                )
            image[noisy, eye] = (image[noisy, eye].double() + std * z.double()).float()
        if rows is not None:
            image = image[index]
        image = image.clamp(0, 1)
        if self.occlusion_view == "blackout":
            image = torch.where(hidden[..., None], 0.0, image)
        s["vision"][index] = torch.where(s["eye_new"][index, :, None], image, s["vision"][index])
        s["eye_new"].index_put_((index,), self._false)

    def _info(self, *args):
        # In float64, .to(dtype) may still alias a state accumulator at reset.
        return {key: value.clone() for key, value in super()._info(*args).items()}
