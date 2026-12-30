"""OpenAI chat logprobs passthrough: any hop that stops forwarding
UserReply.logprobs (engine -> scheduler -> tokenizer -> frontend -> here) must
turn one of these red, including the streaming reasoning branch that silently
dropped the think-model's first tokens.

Run:  PYTHONPATH=python <venv>/bin/python -m pytest tests/server/test_openai_logprobs.py -q
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from types import SimpleNamespace

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

from freetoken.message.frontend import UserReply  # noqa: E402
from freetoken.server.api_models import ChatCompletionRequest  # noqa: E402
from freetoken.server.openai_api import (  # noqa: E402
    handle_chat_completion,
    stream_chat_completion_chunks,
)


def run(coro):
    return asyncio.run(coro)


class FakeState:
    def __init__(self, replies, tool_call_parser="llama3", reasoning_parser=None):
        self.config = SimpleNamespace(
            mm=SimpleNamespace(text_model_only=False, disabled_encoders=frozenset()),
            model_path="/models/unit-model",
            served_model_name="unit-model",
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
        )
        self.replies = replies

    def new_user(self) -> int:
        return 42

    async def send_one(self, msg):
        self.sent = msg

    async def wait_for_ack(self, uid: int):
        assert uid == 42
        for reply in self.replies:
            yield reply


def entry(tok: str, lp: float = -0.1) -> dict:
    return {
        "token": tok,
        "logprob": lp,
        "top_logprobs": [{"token": tok, "logprob": lp}],
    }


def chat_request(**kwargs) -> ChatCompletionRequest:
    payload = {
        "model": "client-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 8,
    }
    payload.update(kwargs)
    return ChatCompletionRequest(**payload)


def reply(text: str, *, finished: bool, logprobs=None, **kw) -> UserReply:
    return UserReply(
        uid=42,
        incremental_output=text,
        finished=finished,
        prompt_tokens_delta=1 if not kw else 0,
        completion_tokens_delta=1,
        logprobs=logprobs,
        **kw,
    )


def parse_sse(chunks: list[bytes]) -> list[dict]:
    events = []
    for chunk in chunks:
        for line in chunk.decode().splitlines():
            if not line.startswith("data: "):
                continue
            data = line.removeprefix("data: ")
            if data != "[DONE]":
                events.append(json.loads(data))
    return events


def collect_stream(req: ChatCompletionRequest, state: FakeState) -> list[dict]:
    async def go():
        return [c async for c in stream_chat_completion_chunks(42, req, state)]

    return parse_sse(run(go()))


def test_non_stream_chat_attaches_logprob_entries():
    entries = [entry(" hel"), entry("lo")]
    state = FakeState(
        [reply(" hello", finished=True, logprobs=entries)],
    )
    response = run(
        handle_chat_completion(
            chat_request(logprobs=1), request=None, state=state, model_sampling={}
        )
    )
    assert response["choices"][0]["logprobs"]["content"] == entries


def test_non_stream_chat_without_logprobs_request_has_none():
    # no logprobs requested -> engine never sets them -> choice.logprobs None
    state = FakeState([reply(" hello", finished=True)])
    response = run(
        handle_chat_completion(chat_request(), request=None, state=state, model_sampling={})
    )
    # no logprobs requested -> generate_full collects none -> key stays absent
    assert "logprobs" not in response["choices"][0]


def test_stream_content_deltas_carry_logprobs():
    state = FakeState(
        [
            reply(" a", finished=False, logprobs=[entry("a")]),
            reply(" b", finished=True, logprobs=[entry("b")]),
        ],
    )
    events = collect_stream(chat_request(stream=True, logprobs=1), state)
    lp_tokens = [
        e["token"]
        for ev in events
        for ch in ev.get("choices", [])
        for e in (ch.get("logprobs") or {}).get("content", [])
    ]
    assert lp_tokens == ["a", "b"]


def test_stream_reasoning_deltas_carry_logprobs():
    # think models emit the first tokens inside the reasoning channel; the
    # T2 regression dropped them because only content chunks were wired.
    state = FakeState(
        [
            reply("<think>thinking", finished=False, logprobs=[entry("think")]),
            reply(" answer", finished=True, logprobs=[entry("ans")]),
        ],
        tool_call_parser="llama3",
        reasoning_parser="qwen3",
    )
    events = collect_stream(chat_request(stream=True, logprobs=1), state)
    # every chunk carrying a logprob block: (channel, tokens) in wire order
    got = [
        ("reasoning" if ch.get("delta", {}).get("reasoning_content") else "content",
         [e["token"] for e in (ch.get("logprobs") or {}).get("content", [])])
        for ev in events for ch in ev.get("choices", [])
        if (ch.get("logprobs") or {}).get("content")
    ]
    # both acks stay inside the thinking block (no </think> yet), so both
    # entries ride reasoning chunks -- the regression dropped them entirely
    assert got == [("reasoning", ["think"]), ("reasoning", ["ans"])], got


def test_stream_without_logprobs_request_omits_logprob_fields():
    state = FakeState(
        [
            reply(" a", finished=False),
            reply(" b", finished=True),
        ],
    )
    events = collect_stream(chat_request(stream=True), state)
    for ev in events:
        for ch in ev.get("choices", []):
            assert ch.get("logprobs") is None
