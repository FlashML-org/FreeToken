from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig

_side_streams: dict[int, torch.cuda.Stream] = {}


def side_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _side_streams.get(device.index)
    if stream is None:
        stream = _side_streams[device.index] = torch.cuda.Stream(device=device)
    return stream


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    Inside a captured graph the shared expert runs on a side stream next to the routed experts.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if hidden_states.is_cuda and torch.cuda.is_current_stream_capturing():
            return self._forward_overlapped(hidden_states).view(num_tokens, hidden_dim)
        router_logits = self.gate.forward(hidden_states)
        shared = self.shared_expert.forward(hidden_states)
        gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
        routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        return shared_gate_mul_add(routed, shared, gate).view(num_tokens, hidden_dim)

    def _forward_overlapped(self, hidden_states: torch.Tensor) -> torch.Tensor:
        main = torch.cuda.current_stream()
        side = side_stream(hidden_states.device)
        side.wait_stream(main)
        # the routed experts get their own copy: they may write into it while the side stream reads hidden_states
        routed_input = hidden_states.clone()
        with torch.cuda.stream(side):
            shared = self.shared_expert.forward(hidden_states)
            gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
        router_logits = self.gate.forward(routed_input)
        routed = self.experts.forward(hidden_states=routed_input, router_logits=router_logits)
        main.wait_stream(side)
        return shared_gate_mul_add(routed, shared, gate)


__all__ = ["Qwen4ExpMoE", "side_stream"]
