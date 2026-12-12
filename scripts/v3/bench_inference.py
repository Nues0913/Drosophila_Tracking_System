"""Check reset parity and measure the frozen policy with and without CUDA graph replay."""

import argparse
import json
import time
from pathlib import Path

import torch
from flytrack_v2.model import load_policy
from flytrack_v3.actor import TransferActor
from flytrack_v3.replay import ReplayActor
from flytrack_v3.train import load_head, sha256


@torch.no_grad()
def bench(policy, head, batch, *, steps=32, actor_type=TransferActor):
    regular = actor_type(policy, head)
    replay = ReplayActor(actor_type(policy, head))
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    for actor in (regular, replay):
        actor.reset(batch, device)
    rng = torch.Generator(device=device).manual_seed(712)

    def random(*size):
        return torch.rand(batch, *size, device=device, generator=rng)

    obs = dict(
        vision=random(2, 721), odor=random(2), wind=random(2), valid=random(4).gt(0.05).float()
    )
    mask = torch.arange(batch, device=device) % 3 == 0
    with torch.cuda.stream(torch.cuda.current_stream()):
        errors = []
        for i in range(16):
            if i == 9:
                for actor in (regular, replay):
                    actor.reset(batch, device)
            obs["vision"] = random(2, 721)
            reset = None if i in (0, 9) else mask if i % 4 == 3 else torch.zeros_like(mask)
            a = regular.act(obs, reset)
            b = replay.act(obs, reset)
            errors.append((a - b).abs().amax())
            torch.testing.assert_close(
                a, b, atol=1e-4, rtol=1e-4, msg=lambda m, i=i: f"step {i}: {m}"
            )
            torch.testing.assert_close(regular.features, replay.features, atol=1e-4, rtol=1e-4)
        speeds = []
        for actor in (regular, replay):
            torch.cuda.synchronize()
            t0 = time.monotonic()
            for _ in range(steps):
                actor.act(obs, mask)
            torch.cuda.synchronize()
            speeds.append(batch * steps / (time.monotonic() - t0))
    return dict(
        variant=policy.variant,
        batch=batch,
        device=torch.cuda.get_device_name(),
        max_error=float(torch.stack(errors).max()),
        eager=speeds[0],
        replay=speeds[1],
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
        torch=str(torch.__version__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--joint", action="store_true")
    parser.add_argument("--batch", type=int, nargs="+", default=[64, 160, 400, 600])
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy = load_policy(args.artifact, device="cuda").eval()
    if args.joint:
        from flytrack_v3.distill import load_joint
        from flytrack_v3.joint import JointActor

        actor_type, loader = JointActor, load_joint
    else:
        actor_type, loader = TransferActor, load_head
    head = loader(args.head, sha256(args.artifact / "SHA256SUMS")).cuda() if args.head else None
    for batch in args.batch:
        print(json.dumps(bench(policy, head, batch, actor_type=actor_type)), flush=True)
