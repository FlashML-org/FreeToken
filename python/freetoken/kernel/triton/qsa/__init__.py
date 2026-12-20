"""Triton kernels for Qwen3.8-Flash-Next QSA sparse attention."""

from .attend import qsa_sparse_paged_attention
from .attend_union import UNION_MIN_ROWS, qsa_sparse_paged_attention_union, qsa_union_supported
from .compress import qsa_store_rows
from .expand import expand_qsa_block_indices
from .plan import qsa_plan_index_writes
from .prepare import FUSED_KV_FORMATS, qsa_prepare
from .score import qsa_mqa_paged
from .topk import qsa_select, qsa_select_scratch_width

__all__ = [
    "FUSED_KV_FORMATS",
    "UNION_MIN_ROWS",
    "expand_qsa_block_indices",
    "qsa_mqa_paged",
    "qsa_plan_index_writes",
    "qsa_prepare",
    "qsa_select",
    "qsa_select_scratch_width",
    "qsa_sparse_paged_attention",
    "qsa_sparse_paged_attention_union",
    "qsa_store_rows",
    "qsa_union_supported",
]
