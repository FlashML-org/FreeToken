"""Tool-call guard: a tools turn that ends in a promise monologue + stop is
retried once with tool_choice=required; everything else passes through."""

import asyncio
from types import SimpleNamespace

import pytest

from freetoken.server import generation
from freetoken.server.function_call_parser import ToolCallItem
from freetoken.server.generation import (
    ContentDelta,
    GenDone,
    GenResult,
    GenSpec,
    ToolCallsDelta,
    _guard_retry_spec,
    _guard_triggered,
    _PROMISE_RE,
)

PROMISE_CN = "我会继续推进网页脚本与样式修补，而不是宣称任务已全部完成。"
PROMISE_EN = "I'll continue moving the webpage work to fixing and verification tests, not claiming every task is finished."
FINAL = "Done. The file was written and all tests pass."


def _state(guard: bool) -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(tool_call_guard=guard))


def _spec(**kw) -> GenSpec:
    return GenSpec(
        messages=[{"role": "user", "content": "hi"}],
        sampling_params=SimpleNamespace(),
        parser_tools=[{"type": "function", "function": {"name": "read_file"}}],
        **kw,
    )


@pytest.mark.parametrize("text", [PROMISE_CN, PROMISE_EN, "接着推进并核查，不能宣布全部完成。", "I will continue fixing it."])
def test_promise_patterns_match(text):
    assert _PROMISE_RE.search(text)


@pytest.mark.parametrize("text", [FINAL, "", "The result is 42.", "I have finished the report."])
def test_promise_patterns_ignore_final_answers(text):
    assert not _PROMISE_RE.search(text)


@pytest.mark.parametrize("text", [
    "任务已完成，下一步建议补充测试。",  # 下一步 in a genuine final answer
    "任务尚未完成，已记录到 issue。",  # status report, not a promise to act
])
def test_promise_patterns_ignore_status_reports(text):
    assert not _PROMISE_RE.search(text)


def test_guard_retry_spec_forces_required():
    assert _guard_retry_spec(_spec()).tool_choice == "required"
    assert _guard_retry_spec(_spec(tool_choice="auto")).tool_choice == "required"


@pytest.mark.parametrize("kw", [
    {"tool_choice": "none"},
    {"tool_choice": {"type": "function", "function": {"name": "read_file"}}},
])
def test_guard_retry_spec_skips_forbidden_or_named(kw):
    assert _guard_retry_spec(_spec(**kw)) is None


def test_guard_retry_spec_skips_structured_output():
    # json_object/json_schema cannot combine with tool_choice=required in the grammar
    assert _guard_retry_spec(_spec(response_format={"type": "json_object"})) is None
    assert _guard_retry_spec(_spec(response_format={"type": "text"})) is not None


def test_guard_retry_spec_needs_tools():
    spec = GenSpec(messages=[], sampling_params=SimpleNamespace())
    assert _guard_retry_spec(spec) is None


def test_guard_triggered_only_for_promise_stop_without_calls():
    assert _guard_triggered(_spec(), "stop", [], PROMISE_CN)
    assert not _guard_triggered(_spec(), "tool_calls", [], PROMISE_CN)
    assert not _guard_triggered(_spec(), "stop", [object()], PROMISE_CN)
    assert not _guard_triggered(_spec(), "stop", [], FINAL)
    assert not _guard_triggered(_spec(), "length", [], PROMISE_CN)


def _result(content: str, finish: str = "stop", calls=None) -> GenResult:
    return GenResult(reasoning="", content=content, tool_calls=calls or [],
                     finish_reason=finish, prompt_tokens=1, completion_tokens=1)


def test_generate_full_retries_promise_stop(monkeypatch):
    seen: list[str | None] = []

    async def fake_full(uid, spec, state):
        seen.append(spec.tool_choice)
        if spec.tool_choice == "required":
            return _result("", "tool_calls", [ToolCallItem(tool_index=0, name="read_file", parameters="{}")])
        return _result(PROMISE_CN)

    async def fake_submit(spec, state):
        return 43

    monkeypatch.setattr(generation, "_generate_full_impl", fake_full)
    monkeypatch.setattr(generation, "submit_generation", fake_submit)
    result = asyncio.run(generation.generate_full(42, _spec(), _state(True), source=None))
    assert result.finish_reason == "tool_calls"
    assert seen == [None, "required"]


def test_generate_full_no_retry_when_guard_off(monkeypatch):
    calls = 0

    async def fake_full(uid, spec, state):
        nonlocal calls
        calls += 1
        return _result(PROMISE_CN)

    monkeypatch.setattr(generation, "_generate_full_impl", fake_full)
    asyncio.run(generation.generate_full(42, _spec(), _state(False), source=None))
    assert calls == 1


def test_generate_events_streams_then_appends_retry_tool_calls(monkeypatch):
    async def fake_events(uid, spec, state, usage):
        if spec.tool_choice == "required":
            usage.prompt_tokens += 10
            usage.completion_tokens += 7
            yield ContentDelta("retry prose that must be dropped")
            yield ToolCallsDelta([ToolCallItem(tool_index=0, name="read_file", parameters="{}")])
            yield GenDone("tool_calls", 10, 7)
        else:
            usage.prompt_tokens += 99
            usage.completion_tokens += 99
            yield ContentDelta(PROMISE_CN)
            yield GenDone("stop", 99, 99)

    async def fake_submit(spec, state):
        return 43

    monkeypatch.setattr(generation, "_generate_events_impl", fake_events)
    monkeypatch.setattr(generation, "submit_generation", fake_submit)
    from freetoken.server.generation import GenUsage
    usage = GenUsage()

    async def collect():
        return [ev async for ev in generation.generate_events(42, _spec(), _state(True), source=None, usage=usage)]
    events = asyncio.run(collect())
    # first attempt streams live; only its GenDone is withheld, retry tool calls follow
    assert isinstance(events[0], ContentDelta) and events[0].text == PROMISE_CN
    assert isinstance(events[1], ToolCallsDelta)
    assert events[-1].finish_reason == "tool_calls"
    assert sum(isinstance(ev, GenDone) for ev in events) == 1
    assert "retry prose" not in "".join(getattr(ev, "text", "") for ev in events)
    # usage reports the retry only, not the discarded attempt
    assert (usage.prompt_tokens, usage.completion_tokens) == (10, 7)


def test_generate_events_passes_through_final_answer(monkeypatch):
    async def fake_events(uid, spec, state, usage):
        yield ContentDelta(FINAL)
        yield GenDone("stop", 1, 5)

    monkeypatch.setattr(generation, "_generate_events_impl", fake_events)
    async def collect():
        return [ev async for ev in generation.generate_events(42, _spec(), _state(True), source=None)]
    events = asyncio.run(collect())
    assert events[0].text == FINAL
    assert events[-1].finish_reason == "stop"
