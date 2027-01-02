"""_logprob_entries turns sampler pack rows [n, 1+2N] into vLLM-shaped dicts.
Red for: pack layout drift, dict-shape drift, loss of the None fast path
(freeing non-logprobs requests from the tokenizer), and the NaN/-inf handling
that marks grammar-masked rows as None entries.

Run:  PYTHONPATH=python <venv>/bin/python -m pytest tests/scheduler/test_scheduler_logprobs.py -q
"""

from __future__ import annotations

import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from freetoken.scheduler.scheduler import _logprob_entries  # noqa: E402

NEG_INF = float("-inf")


class FakeTokenizer:
    def __init__(self):
        self.decode_calls: list[int] = []

    def decode(self, ids, skip_special_tokens=False):
        assert len(ids) == 1
        self.decode_calls.append(ids[0])
        return f"t{ids[0]}"


def test_none_rows_short_circuit_to_none():
    tok = FakeTokenizer()
    assert _logprob_entries(None, tok, ["a"]) is None
    assert tok.decode_calls == []  # non-logprobs requests must not touch the tokenizer


def test_pack_row_becomes_vllm_shaped_entry():
    tok = FakeTokenizer()
    rows = torch.tensor([[-0.5, 7.0, 9.0, -0.5, -2.0]])  # [1, 1+2*2]
    out = _logprob_entries(rows, tok, [7])
    assert out == [
        {
            "token": "t7",
            "logprob": -0.5,
            "top_logprobs": [{"token": "t7", "logprob": -0.5}, {"token": "t9", "logprob": -2.0}],
        }
    ]


def test_all_missing_distribution_yields_none_entry():
    tok = FakeTokenizer()
    rows = torch.tensor([[NEG_INF, NEG_INF, NEG_INF, NEG_INF, NEG_INF]])
    out = _logprob_entries(rows, tok, [3])
    assert out == [None]  # grammar-masked / no-distribution row


def test_nan_sampled_kept_when_tops_present():
    tok = FakeTokenizer()
    rows = torch.tensor([[float("nan"), 5.0, NEG_INF, -0.25, NEG_INF]])
    (entry,) = _logprob_entries(rows, tok, [5])
    assert entry["logprob"] is None
    assert entry["top_logprobs"] == [{"token": "t5", "logprob": -0.25}]  # -inf tops filtered


def test_repeated_ids_decode_once():
    tok = FakeTokenizer()
    rows = torch.tensor([[-0.1, 4.0, -0.1], [-0.2, 4.0, -0.2]])
    out = _logprob_entries(rows, tok, [4, 4])
    assert [e["token"] for e in out] == ["t4", "t4"]
    assert tok.decode_calls == [4]  # per-call cache, one decode per hot id
