"""Optional CUDA graph replay of frozen policy inference.

State and observation buffers have stable addresses. The first action resets every
row, including on a second call to reset, so capture/warmup can never count as an
environment step. Timing and counterfactual observation changes remain outside.
"""

import torch


class ReplayActor:
    def __init__(self, actor):
        self.actor = actor
        self.graph = None

    def reset(self, batch, device):
        if torch.device(device).type != "cuda":
            raise ValueError("policy replay requires CUDA")
        if self.graph is None:
            # V2 holds these constants outside the module buffers. The usual
            # sense() copies them to CUDA each step, which capture forbids.
            encoder = self.actor.policy.encoder
            if encoder.channel_fractions is not None:
                encoder.channel_fractions = encoder.channel_fractions.to(device)
            self.actor.reset(batch, device)
            # initial_central_state reads from this frozen resting voltage when
            # the graph applies a row mask. Another actor sharing the policy can
            # refresh its cache at any time, including between two test episodes.
            self.rest = getattr(self.actor.policy, "_rest_cache", None)
            self.batch = batch
            self.mask = torch.ones(batch, dtype=torch.bool, device=device)
        elif batch != self.batch:
            raise ValueError("different batch size for a captured policy")
        self.first = True

    @torch.no_grad()
    def _capture(self, obs):
        actor = self.actor
        self.inputs = {k: v.clone() for k, v in obs.items()}
        # Tensor addresses embedded in a graph remain valid only while the
        # original buffers still have owners. actor.act rebinds every state.
        self.buffers = (actor.sensory, actor.central, actor.history)
        sensory, central, history = self.buffers

        def update():
            actor.sensory, actor.central, actor.history = sensory, central, history
            actor.fresh = False
            action = actor.act(self.inputs, self.mask)
            for old, new in zip(sensory, actor.sensory, strict=True):
                old.copy_(new)
            central.copy_(actor.central)
            for old, new in zip(history, actor.history, strict=True):
                old.copy_(new)
            return action, actor.features

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                update()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.action, self.output = update()

    @torch.no_grad()
    def act(self, obs, reset_mask):
        if self.first:
            self.mask.fill_(True)
        elif reset_mask is None:
            self.mask.zero_()
        else:
            self.mask.copy_(reset_mask)
        if self.graph is None:
            self._capture(obs)
        else:
            if set(obs) != set(self.inputs):
                raise ValueError("changed observation fields")
            for k, x in obs.items():
                if x.shape != self.inputs[k].shape or x.dtype != self.inputs[k].dtype:
                    raise ValueError("changed observation shape or dtype")
                self.inputs[k].copy_(x)
        self.graph.replay()
        self.first = False
        self.features = self.output.clone()
        return self.action.clone()
