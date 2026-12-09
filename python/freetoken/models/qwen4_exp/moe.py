from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from freetoken.distributed import get_parallel
from freetoken.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from freetoken.models.qwen3_5_moe.moe import Qwen3_5MoE
from freetoken.moe.fused import fused_topk
from freetoken.utils import aux_stream, if_runs_in_parallel, maybe_run_parallel

if TYPE_CHECKING:
    from freetoken.models.config import ModelConfig


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    Inside a captured graph the shared expert runs on the aux stream beside the routed experts.
    """

    def __init__(self, config: ModelConfig, layer_id: int | None = None, *, prefix: str = ""):
        super().__init__(config, layer_id, prefix=prefix)
        self._tp = get_parallel().tp
        self._aux_stream = aux_stream() if torch.cuda.is_available() else None
        self._aux_events = (torch.cuda.Event(), torch.cuda.Event()) if torch.cuda.is_available() else (None, None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        output = shared_gate_mul_add(*self.forward_parts(hidden_states))
        return self._tp.all_reduce(output).view(num_tokens, hidden_dim)

    def forward_parts(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return routed and shared rank-local outputs with their shared gate."""
        hidden_dim = hidden_states.shape[-1]
        x = hidden_states.view(-1, hidden_dim)

        def shared():
            return self.shared_expert.forward(x, reduce=False), shared_gate_sigmoid(x, self.shared_expert_gate.weight.view(-1))

        def routed():
            # in parallel the experts get their own copy: they may write into their input while the shared branch reads x
            y = x.clone() if if_runs_in_parallel(self._aux_stream) else x
            router_logits = self.gate.forward(y)
            if self._tp.size == 1:
                return self.experts.forward(hidden_states=y, router_logits=router_logits)
            weights, ids = fused_topk(
                hidden_states=y, gating_output=router_logits,
                topk=self.experts.top_k, renormalize=self.experts.renormalize,
            )
            return self.experts.routed_forward(y, weights, ids, reduce=False)

        # Join the local partials before the main-stream collective in forward().
        (shared_out, gate), routed_out = maybe_run_parallel(shared, routed, *self._aux_events, self._aux_stream)
        return routed_out, shared_out, gate


__all__ = ["Qwen4ExpMoE"]
