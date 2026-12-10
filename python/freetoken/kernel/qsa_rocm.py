"""Four-row paged FP8 QSA decode on gfx1100."""

from __future__ import annotations

import errno
import functools

import torch


def try_gfx1100_decode(q, indices, pool, layer_id, md, positions) -> torch.Tensor | None:
    return try_gfx1100_fp8_decode(
        q, pool.k_cache(layer_id), pool.v_cache(layer_id), indices, md.block_table, md.token_to_req,
        kv_format=pool.kv_format, k_scale=pool.k_scale(layer_id), v_scale=pool.v_scale(layer_id),
        positions=positions,
    )


@functools.cache
def _bind(device_index: int, heads: int):
    from . import jit

    # A loaded HIP module belongs to the active device context.
    try:
        partial, merge = jit.load("rocm/qsa_fp8.hip", [f"qsa_partial<{heads}>", "qsa_merge<256>"])
    except OSError as exc:
        # A runtime-only install can lack hipcc or a writable cache for a new specialization.
        if exc.errno not in (errno.ENOENT, errno.EACCES, errno.EROFS):
            raise
        return None
    return jit.host().qsa_fp8_bind(partial, merge)


def try_gfx1100_fp8_decode(
    q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None, *,
    kv_format, k_scale, v_scale, positions,
) -> torch.Tensor | None:
    """Return the HIP result, or None when the backend should use its generic reader."""
    metadata = (logical_indices, block_table, token_to_req, positions)
    if not (
        kv_format.name == "fp8_per_token_head"
        and q.shape in ((4, 16, 256), (4, 24, 256)) and q.dtype == torch.bfloat16
        and k_cache.shape[1:] == (64, 2, 256) and v_cache.shape == k_cache.shape
        and k_cache.dtype == v_cache.dtype == torch.uint8
        and all(t.stride(-1) == 1 for t in (q, k_cache, v_cache))
        and (out is None or (out.shape == q.shape and out.dtype == q.dtype and out.stride(-1) == 1 and out.device == q.device))
        and logical_indices.ndim == 2 and logical_indices.shape[0] == 4 and logical_indices.shape[1] > 0
        and block_table.ndim == 2 and token_to_req.shape == (4,)
        and positions is not None and positions.shape == (4,)
        and all(t.dtype == torch.int32 and t.stride(-1) == 1 for t in metadata)
        and all(
            s is not None and s.dtype == torch.float32 and s.shape[:2] == (k_cache.shape[0] * 64, 2)
            and s.shape[2:] in ((), (1,)) and s.stride(1) == 1 for s in (k_scale, v_scale)
        )
        and all(t.device == q.device for t in (k_cache, v_cache, k_scale, v_scale, *metadata))
    ):
        return None

    heads = q.shape[1]
    with torch.cuda.device(q.device):
        launch = _bind(q.device.index, heads)
        if launch is None:
            return None
        tiles = (logical_indices.shape[1] + 15) // 16
        splits = min(1 << (tiles.bit_length() - 1), 64 if heads == 16 else 32)
        if out is None:
            out = torch.empty_like(q)
        if splits == 1:
            partial = lse = out
        else:
            partial = torch.empty((splits, *q.shape), dtype=torch.float32, device=q.device)
            lse = torch.empty((splits, 4, heads), dtype=torch.float32, device=q.device)
        launch(
            q, k_cache, v_cache, k_scale, v_scale, logical_indices, block_table, token_to_req,
            positions, partial, lse, out, splits,
        )
        return out
