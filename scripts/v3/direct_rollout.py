"""Whole training episodes with common random numbers, without an action sampler.

All rows have private sensory states and membrane voltages. Only the frozen
encoder is shared. Candidate weights are constant from reset to termination.
This runner is never used for the development gates or for deployment.
"""

from __future__ import annotations

import torch
from flytrack_v3.circuit import PLASTIC, install, observations
from flytrack_v3.direct_search import HORIZON, LABELS, N

from scripts.v3.circuit_world import episode_numbers, settings, simulation


def first_episode(fields: torch.Tensor, horizon=HORIZON):
    """Reduce post-step facts up to and including the first terminal step."""
    if fields.ndim != 3 or fields.size(1) != horizon or fields.size(2) != 7:
        raise ValueError("incomplete post-step records")
    ended, contact, tracked, success, cumulative, near, invalid = fields.unbind(-1)
    end = ended.bool()
    last = end.int().argmax(1)
    rows = torch.arange(len(last), device=last.device)
    live = torch.arange(horizon, device=last.device)[None] <= last[:, None]
    hits = (tracked * live).sum(1)
    steps = last + 1
    terminal = contact[rows, last]
    ok = (steps == horizon) & (5 * hits >= 4 * horizon) & (terminal == 0)
    if not (
        end.any(1).all()
        and torch.isfinite(fields).all()
        and not invalid[live].any()
        and (contact[live] >= 0).all()
        and (contact[live] <= 3).all()
        and not contact[live & ~end].any()
        and ((steps == horizon) | (terminal > 0)).all()
        and ((tracked[live] == 0) | (tracked[live] == 1)).all()
        and torch.equal(hits.long(), torch.round(cumulative[rows, last] * steps).long())
        and torch.equal(ok, success[rows, last].bool())
    ):
        raise ValueError("invalid rollout, early truncation or bad first terminal")
    return torch.stack((steps, hits, terminal, ok, (near * live).sum(1)), 1).long()


class Population:
    """Independent circuits. No sample can read another candidate's outputs."""

    def __init__(self, circuits, width, *, capture):
        self.policies = tuple(c.policy for c in circuits)
        self.n = width
        self.batch = len(circuits) * width
        self.capture = capture
        self.graph = None
        self.p = self.policies[0]
        self.device = self.p.log_std.device
        if capture and self.device.type != "cuda":
            raise ValueError("CUDA requested without CUDA device")
        if (
            len({c.initial_frozen for c in circuits}) != 1
            or len({c.parent_digest for c in circuits}) != 1
            or len({p.core.gain_theta.data_ptr() for p in self.policies}) != len(circuits)
            or any(p.training or p.log_std.device != self.device for p in self.policies)
        ):
            raise ValueError("population requires independent copies of the same parent")
        ep = self.p.encoder
        if ep.channel_fractions is not None:
            ep.channel_fractions = ep.channel_fractions.to(self.device)

    @torch.no_grad()
    def reset(self, candidates):
        initial = []
        for p, w in zip(self.policies, candidates, strict=True):
            if set(w) != set(PLASTIC):
                raise ValueError("only the registered three vectors may vary")
            install(p, w)
            p.refresh_rest_state(full=True)
            initial.append(p.initial_central_state(self.n, self.device))
        self.initial = (self.p.initial_sensory_state(self.batch, self.device), initial)
        if self.graph is None:
            self.sensory, self.central = self.initial
        else:
            self._reset_buffers()

    def _reset_buffers(self):
        for old, new in zip(
            (*self.sensory, *self.central), (*self.initial[0], *self.initial[1]), strict=True
        ):
            old.copy_(new)

    def _step(self, obs):
        code, sensory = self.p.sense(obs, self.sensory)
        commands = []
        for p, x, state in zip(self.policies, code.split(self.n), self.central, strict=True):
            result = p.forward_code(x, state)
            state.copy_(result.central_state)
            commands.append(result.dist.mode())
        for old, new in zip(self.sensory, sensory, strict=True):
            old.copy_(new)
        return torch.cat(commands)

    def _record(self, obs):
        self.inputs = {k: v.clone() for k, v in obs.items()}
        # Warm-up and recording may mutate state. Both start from throwaway copies.
        self.sensory = type(self.sensory)(*(t.clone() for t in self.initial[0]))
        self.central = [v.clone() for v in self.initial[1]]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step(self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step(self.inputs)
        self._reset_buffers()

    @torch.no_grad()
    def act(self, obs):
        checked = observations(obs, self.p.contract)
        if not self.capture:
            return self._step(checked)
        if self.graph is None:
            self._record(checked)
        for k, v in checked.items():
            if v.shape != self.inputs[k].shape:
                raise ValueError("training batch changed during replay")
            self.inputs[k].copy_(v)
        self.graph.replay()
        return self.out.clone()


class TrainingEpisodes:
    """The only interface between the learner and the real V3 simulator."""

    def __init__(self, circuits, *, capture=True):
        self.actor = Population(circuits, N, capture=capture)
        self.cfg = settings()[0]
        self.size = len(circuits)
        self.worlds = {}
        self.device = self.actor.device

    @torch.no_grad()
    def run(self, world, offset, candidates, *, check_duplicates=False):
        seq = episode_numbers(self.cfg, "collect", 1, offset, N)
        seeds = torch.tensor(seq * self.size, device=self.device)
        if world not in self.worlds:
            self.worlds[world] = simulation(
                self.actor.p.contract,
                world,
                self.cfg["motions"],
                list(LABELS) * self.size,
                self.device,
            )
        sim = self.worlds[world]
        self.actor.reset(candidates)
        obs = sim.reset(None, seeds)
        motion = sim._state["wander"].reshape(self.size, N).clone()
        if not torch.equal(motion, motion[:1].expand_as(motion)) or not torch.equal(
            sim._state["seed"], seeds
        ):
            raise ValueError("training episodes are not paired")
        trace = []
        probes = []
        for t in range(HORIZON):
            action = self.actor.act(obs)
            result = sim.step(action)
            info = result.info
            invalid = (
                ~torch.isfinite(action).all(1)
                | ~torch.isfinite(sim._state["puff_xy"]).all(dim=(1, 2))
                | (info["collision"] != (info["contact_code"] > 0))
                | (result.terminated != info["collision"])
            )
            trace.append(
                torch.stack(
                    (
                        result.terminated | result.truncated,
                        info["contact_code"],
                        info["tracked"],
                        info["episode_success"],
                        info["episode_tracking_fraction"],
                        info["score_distance_m"] <= 2.0,
                        invalid,
                    ),
                    dim=1,
                )
            )
            obs = result.obs
            if check_duplicates and t in (0, 1, 40, 159, 160, 200, 440, 759, 760, 1199):
                probes.append(action.clone())
        raw = torch.stack(trace, dim=1)
        scores = first_episode(raw).reshape(self.size, N, 5)
        if check_duplicates:
            # Dead rows may have auto-reset with unrelated draws. Compare only live steps.
            for ix, commands in zip(
                (0, 1, 40, 159, 160, 200, 440, 759, 760, 1199), probes, strict=True
            ):
                active = scores[0, :, 0] > ix
                x = commands.reshape(self.size, N, 2)[:, active]
                if not torch.equal(x, x[:1].expand_as(x)):
                    raise ValueError("repeated training row actions differ")
            if not torch.equal(scores, scores[:1].expand_as(scores)):
                raise ValueError("repeated training episode scores differ")
        return motion[0].long().cpu().numpy(), scores.cpu().numpy()
