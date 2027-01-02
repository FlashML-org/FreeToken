"""Streaming causal top-k over Lightning-Indexer scores vs a dense fp32 reference.

The dense path materializes [B, S, T] fp32 (464 MiB at S=1024, T~113k) and OOMs
long-context prefill on a 32 GB card; the streaming variant must return the
same picks from bounded tiles.
"""

from __future__ import annotations

import pytest
import torch

from freetoken.kernel.triton.dsv4.indexer import indexer_topk_streaming

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _reference(q, k, weights, *, start_pos, topk):
    """Dense fp32 causal top-k: query i sees keys <= start_pos + i."""
    scores = torch.einsum("bshd,btd->bsht", q.float(), k.float()).relu_()
    scores = (scores * weights.float().unsqueeze(-1)).sum(2)
    live = (start_pos + torch.arange(1, q.shape[1] + 1, device=q.device)).view(1, -1, 1)
    scores.masked_fill_(torch.arange(k.shape[1], device=q.device).view(1, 1, -1) >= live, float("-inf"))
    picks = scores.topk(min(topk, k.shape[1]), dim=-1)[1]
    if picks.shape[-1] < topk:
        picks = torch.nn.functional.pad(picks, (0, topk - picks.shape[-1]), value=-1)
    return torch.where(picks >= live, -1, picks)


def _case(B, S, T, H, D, topk, start_pos, seed, s_block=7, t_block=11):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, S, H, D, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(B, S, H, device="cuda", dtype=torch.bfloat16, generator=g)
    got = indexer_topk_streaming(
        q, k, w, start_pos=start_pos, seqlen=S, topk=topk,
        s_block=s_block, t_block=t_block,
    )
    want = _reference(q, k, w, start_pos=start_pos, topk=topk)
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize(
    "B,S,T,topk,start_pos",
    [
        (1, 37, 300, 5, 3),    # history offset, many keys past the causal bound
        (1, 50, 20, 8, 0),     # fewer keys than topk on early rows
        (2, 13, 13, 13, 0),    # topk == T
        (1, 1, 1, 1, 0),       # single query, single key
    ],
)
def test_streaming_matches_dense(B, S, T, topk, start_pos):
    _case(B, S, T, H=8, D=64, topk=topk, start_pos=start_pos, seed=7)


def test_streaming_empty_key_history_is_all_sentinel():
    q = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.empty(1, 0, 64, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1, 4, 8, device="cuda", dtype=torch.bfloat16)
    got = indexer_topk_streaming(q, k, w, start_pos=0, seqlen=4, topk=3)
    assert got.shape == (1, 4, 3)
    assert (got == -1).all()
