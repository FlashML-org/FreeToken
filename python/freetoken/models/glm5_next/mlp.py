"""Clamped-SwiGLU MLP for GLM-5.3-Flash's leading dense layers, shared experts and vision tower.

Same shape as glm_moe_dsa's GlmDsaGatedMLP (every projection built from the QuantConfig), but the activation
is the GLM-5.3 clamped SwiGLU (``swiglu_limit``):
``clamp(gate, max=L) * sigmoid(gate_clamped) * clamp(up, +-L)``.

Under tensor parallelism the decoder's MLPs split column/row over ``get_parallel().tp``: each rank holds
``intermediate_size / tp`` of the gate and up rows and the matching down columns, and the partial outputs sum. The
vision tower passes ``group=SINGLE_GROUP`` so its MLPs stay replicated.
"""

from __future__ import annotations


import torch
from freetoken.distributed import ParallelGroup, get_parallel
from freetoken.layers import BaseOP, LinearColParallel, LinearRowParallel, swiglu_clamp_and_mul
from freetoken.utils import nvtx_annotate


class GlmRowParallel(LinearRowParallel):
    """Reduce unquantized BF16 shards before rounding the complete projection."""

    def __init__(self, *args, quant_config=None, **kwargs):
        super().__init__(*args, quant_config=quant_config, **kwargs)
        self._wide = quant_config is None and self._group.size > 1 and self.bias is None

    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        if (self._wide and reduce
                and x.is_cuda and x.ndim == 2 and x.dtype == self.weight.dtype == torch.bfloat16):
            partial = torch.mm(x, self.weight.T, out_dtype=torch.float32)
            return self._group.all_reduce(partial).to(x.dtype)
        return super().forward(x, reduce=reduce)


class Glm5NextGatedMLP(BaseOP):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float | None = None,
        *,
        has_bias: bool = False,
        group: ParallelGroup | None = None,
        quant_config=None,
        prefix: str = "",
    ):
        group = group or get_parallel().tp
        assert not (has_bias and group.size > 1), "a split MLP would add the down bias once per rank"
        self.gate_proj = LinearColParallel(
            hidden_size, intermediate_size, has_bias=has_bias,
            quant_config=quant_config, prefix=f"{prefix}.gate_proj", group=group,
        )
        self.up_proj = LinearColParallel(
            hidden_size, intermediate_size, has_bias=has_bias,
            quant_config=quant_config, prefix=f"{prefix}.up_proj", group=group,
        )
        self.down_proj = GlmRowParallel(
            intermediate_size, hidden_size, has_bias=has_bias,
            quant_config=quant_config, prefix=f"{prefix}.down_proj", group=group,
        )
        self.swiglu_limit = swiglu_limit

    @nvtx_annotate("MLP")
    def forward(self, x: torch.Tensor, *, reduce: bool = True) -> torch.Tensor:
        """``reduce=False`` returns this rank's partial sum, for a caller that folds it into a later
        all-reduce."""
        gate = self.gate_proj.forward(x)
        up = self.up_proj.forward(x)
        del x
        if self.swiglu_limit is None:
            import torch.nn.functional as F

            return self.down_proj.forward(F.silu(gate) * up, reduce=reduce)
        gated = swiglu_clamp_and_mul(
            torch.cat([gate, up], dim=-1), alpha=1.0, limit=self.swiglu_limit
        )
        return self.down_proj.forward(gated, reduce=reduce)


__all__ = ["Glm5NextGatedMLP"]
