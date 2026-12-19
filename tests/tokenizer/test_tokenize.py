from __future__ import annotations

import json
import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

from freetoken.core import SamplingParams
from freetoken.message import TokenizeMsg
from freetoken.tokenizer.renderers.dsv4 import Dsv41Renderer, Dsv4Renderer, _dsv4_arguments_str
from freetoken.tokenizer.tokenize import TokenizeManager
from freetoken.tokenizer.inline_system import InlineSystemError, normalize_inline_system, probe_inline_system


def test_fold_keeps_leading_system_and_appends_text_without_mutation():
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image"}},
                                     {"type": "text", "text": "question"}]},
        {"role": "system", "content": "instruction 1"},
        {"role": "system", "content": "instruction 2"},
    ]
    original = deepcopy(messages)
    result = normalize_inline_system(messages, "fold")
    assert result == [messages[0], {"role": "user", "content": [
        messages[1]["content"][0], {"type": "text", "text": "question\n\ninstruction 1\n\ninstruction 2"}]}]
    assert messages == original


@pytest.mark.parametrize("mode", ["preserve", "fold"])
def test_inline_system_waits_for_all_parallel_tool_results(mode):
    messages = [
        {"role": "system", "content": "stable"}, {"role": "user", "content": "question"},
        {"role": "assistant", "reasoning_content": "reason", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "system", "content": "before results"},
        {"role": "tool", "tool_call_id": "a", "content": "result a"},
        {"role": "system", "content": "between results"},
        {"role": "tool", "tool_call_id": "b", "content": "result b"},
        {"role": "system", "content": "after results"},
    ]
    original = deepcopy(messages)
    result = normalize_inline_system(messages, mode)
    assert [m["tool_call_id"] for m in result if m["role"] == "tool"] == ["a", "b"]
    assert result[2] == messages[2]
    assert [m["role"] for m in result[3:5]] == ["tool", "tool"]
    if mode == "fold":
        assert len(result) == 5
        assert result[-1]["content"] == "result b\n\nbefore results\n\nbetween results\n\nafter results"
    else:
        assert [m["content"] for m in result[5:]] == ["before results", "between results", "after results"]
    assert messages == original


@pytest.mark.parametrize("mode", ["preserve", "fold"])
def test_inline_system_does_not_hide_missing_tool_results(mode):
    messages = [{"role": "assistant", "tool_calls": [{"id": "missing"}]},
                {"role": "system", "content": "instruction"}]
    with pytest.raises(InlineSystemError, match="missing tool results"):
        normalize_inline_system(messages, mode)


def test_fold_after_assistant_prepends_next_user_or_supplies_a_user_turn():
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "answer"},
                {"role": "system", "content": "instruction"}]
    assert normalize_inline_system(messages, "fold")[-1] == {"role": "user", "content": "instruction"}
    result = normalize_inline_system(messages + [{"role": "user", "content": "next"}], "fold")
    assert result == messages[:2] + [{"role": "user", "content": "instruction\n\nnext"}]


def test_preserve_keeps_instruction_role_and_only_folds_without_a_stable_system():
    messages = [{"role": "system", "content": "stable"}, {"role": "user", "content": "question"},
                {"role": "system", "content": "late"}]
    assert normalize_inline_system(messages, "preserve") == messages
    assert normalize_inline_system(messages[1:], "preserve") == [{"role": "user", "content": "question\n\nlate"}]


class ProbeTokenizer:
    vocabulary = {text: 10000+i for i, text in enumerate(
        ["<system>", "</system>", "<user>", "</user>", "<assistant>", "</assistant>",
         "<tool>", "</tool>", "<think>", "</think>"])}
    all_special_ids = list(vocabulary.values())

    def get_added_vocab(self):
        return self.vocabulary

    def encode(self, text, **kwargs):
        import re
        parts = re.split("(" + "|".join(re.escape(x) for x in self.vocabulary) + ")", text)
        return [token for part in parts for token in ([self.vocabulary[part]] if part in self.vocabulary else map(ord, part))]

    def decode(self, ids):
        inverse = {v: k for k, v in self.vocabulary.items()}
        return "".join(inverse[x] if x in inverse else chr(x) for x in ids)


@pytest.mark.parametrize("behavior,expected", [("preserve", "preserve"), ("reject", "fold"),
    ("drop", "fold"), ("bare", "fold"), ("user", "fold"), ("rewrite", "fold"),
    ("after_generation", "fold"), ("drop_reasoning", "fold")])
def test_renderer_probe_checks_more_than_template_acceptance(behavior, expected):
    def render(messages):
        inline = any(m["role"] == "system" for m in messages[1:])
        output, late = "", ""
        for i, message in enumerate(messages):
            role, content = message["role"], message.get("content", "")
            if role == "system" and i:
                if behavior == "reject":
                    raise ValueError("system first only")
                if behavior == "drop":
                    continue
                if behavior == "bare":
                    output += content
                    continue
                if behavior == "user":
                    role = "user"
                if behavior == "after_generation":
                    late += content
                    continue
            if behavior == "rewrite" and inline and i == 0:
                content = "changed head"
            reason = message.get("reasoning_content")
            if reason and not (behavior == "drop_reasoning" and inline):
                content = "<think>" + reason + "</think>" + content
            output += f"<{role}>{content}</{role}>"
        return output + "<assistant>" + late
    assert probe_inline_system(render, ProbeTokenizer())[0] == expected


@pytest.mark.parametrize("position", ["middle", "trailing", "tool result"])
@pytest.mark.parametrize("metadata", ["Reasoning strength: high. Valid recipients: self, user.", "tool schema " * 1000],
                         ids=["metadata", "tools"])
def test_inline_probe_rejects_repeated_system_metadata(position, metadata):
    def render(messages):
        output = ""
        for i, message in enumerate(messages):
            role = message["role"]
            content = message.get("content", "")
            if role == "system" and i:
                if i < len(messages)-1:
                    location = "middle"
                else:
                    location = "tool result" if messages[i-1]["role"] == "tool" else "trailing"
                if location == position:
                    content += metadata
            content = message.get("reasoning_content", "") + content
            output += f"<{role}>{content}</{role}>"
        return output + "<assistant>"

    mode, reason = probe_inline_system(render, ProbeTokenizer())
    assert mode == "fold"
    assert "overhead" in reason


def test_inline_probe_allows_small_role_framing_overhead():
    def render(messages):
        return "".join(f'<{m["role"]}>' + ("role: " if m["role"] == "system" else "")
                       + m.get("reasoning_content", "") + m.get("content", "")
                       + f'</{m["role"]}>' for m in messages) + "<assistant>"

    assert probe_inline_system(render, ProbeTokenizer())[0] == "preserve"


def test_inline_probe_folds_when_user_insertion_cannot_be_measured():
    def render(messages):
        rewrite = any(m["role"] == "user" and m.get("content") == "Echo inline instruction" for m in messages)
        return ("changed head" if rewrite else "stable head") + "".join(
            f'<{m["role"]}>' + m.get("reasoning_content", "") + m.get("content", "")
            + f'</{m["role"]}>' for m in messages) + "<assistant>"

    mode, reason = probe_inline_system(render, ProbeTokenizer())
    assert mode == "fold"
    assert "cannot isolate" in reason


def test_inline_probe_cache_is_scoped_to_tools_and_render_kwargs(monkeypatch):
    import freetoken.tokenizer.tokenize as module
    calls = []
    monkeypatch.setattr(module, "probe_inline_system", lambda *_: (calls.append(1) or ("fold", "test")))
    manager = TokenizeManager(FakeTokenizer())
    for _ in range(3):
        assert manager.inline_system_mode(None, {}) == "fold"
    manager.inline_system_mode([], {})
    manager.inline_system_mode(None, {"enable_thinking": True})
    assert len(calls) == 3


def test_inline_policy_is_opt_in_and_not_forwarded_to_templates():
    tokenizer = FakeTokenizer()
    manager = TokenizeManager(tokenizer)
    messages = [{"role": "user", "content": "question"}, {"role": "system", "content": "instruction"}]
    msg = TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams())
    manager.render_prompt(msg)
    assert tokenizer.chat_template_messages == messages
    msg.inline_system_policy = "fold"
    manager.render_prompt(msg)
    assert tokenizer.chat_template_messages == [{"role": "user", "content": "question\n\ninstruction"}]
    assert "inline_system_policy" not in tokenizer.chat_template_kwargs


@pytest.mark.needs_weights
@pytest.mark.parametrize("variable,expected_mode", [
    ("FREETOKEN_DSV4_MODEL", "fold"),
    ("FREETOKEN_INLINE_GLM_MODEL", "preserve"),
    ("FREETOKEN_INLINE_QWEN_MODEL", "fold"),
])
def test_native_model_inline_system_tool_history(variable, expected_mode):
    from transformers import AutoTokenizer
    from freetoken.server.anthropic_api import convert_anthropic_to_genspec
    from freetoken.server.anthropic_models import AnthropicMessagesRequest

    path = os.environ.get(variable)
    if not path:
        pytest.skip(f"set {variable} to a local checkpoint")
    manager = TokenizeManager(AutoTokenizer.from_pretrained(path, local_files_only=True))
    data = {
        "model": "local", "max_tokens": 64, "system": "Stable project instructions.",
        "thinking": {"type": "enabled"},
        "tools": [{"name": "read", "input_schema": {"type": "object", "properties": {}}}],
        "messages": [
            {"role": "user", "content": "Inspect source:\n" + "value = 1\n" * 512},
            {"role": "system", "content": "Keep all existing tests."},
        ],
    }
    ids, prompts = [], []
    for turn in (1, 2):
        data["messages"].extend([
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": f"Retained thought {turn}.", "signature": ""},
                {"type": "tool_use", "id": f"read_{turn}", "name": "read", "input": {}},
            ]},
            {"role": "system", "content": f"During tool call {turn}."},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"read_{turn}", "content": f"Source result {turn}."},
            ]},
            {"role": "system", "content": f"Remaining budget: {1000-turn}."},
        ])
        req = AnthropicMessagesRequest.model_validate(data)
        spec = convert_anthropic_to_genspec(req, {})
        assert manager.inline_system_mode(spec.template_tools, spec.chat_template_kwargs) == expected_mode
        original = deepcopy(spec.messages)
        msg = TokenizeMsg(uid=turn, text=spec.messages, tools=spec.template_tools,
                          sampling_params=spec.sampling_params, chat_template_kwargs=spec.chat_template_kwargs,
                          inline_system_policy=spec.inline_system_policy)
        prompts.append(manager.render_prompt(msg))
        ids.append(manager.tokenize([msg])[0].input_ids.tolist())
        assert spec.messages == original
        assert prompts[-1].count("Keep all existing tests.") == 1
        assert "Retained thought 1." in prompts[-1]
        for previous in range(1, turn+1):
            assert prompts[-1].count(f"During tool call {previous}.") == 1
            assert prompts[-1].count(f"Remaining budget: {1000-previous}.") == 1
    common = next((i for i, pair in enumerate(zip(*ids)) if pair[0] != pair[1]), min(map(len, ids)))
    assert common >= len(ids[0]) - 64
    assert common > 2048


@pytest.mark.needs_weights
@pytest.mark.parametrize("tool_count", [0, 20])
def test_native_muse_inline_system_does_not_repeat_environment(tool_count):
    from transformers import AutoTokenizer

    path = os.environ.get("FREETOKEN_MUSE_MODEL")
    if not path:
        pytest.skip("set FREETOKEN_MUSE_MODEL to a local checkpoint")
    manager = TokenizeManager(AutoTokenizer.from_pretrained(path, local_files_only=True))
    tools = [{"type": "function", "function": {"name": f"read_{i}",
              "description": "Inspect the repository source. " * 100,
              "parameters": {"type": "object", "properties": {}}}} for i in range(tool_count)] or None
    messages = [{"role": "system", "content": "Stable instructions."},
                {"role": "user", "content": "Inspect this file.\n" + "value = 1\n" * 256}]
    # 1.0 repeats the environment block on every system turn, so the manager folds them into one;
    # 1.5 renders it for the first turn only, so the renderer's own turns are kept as they are
    repeats = manager.render_prompt(TokenizeMsg(
        uid=99, text=[{"role": "system", "content": "a"}, {"role": "user", "content": "b"},
                      {"role": "system", "content": "c"}], tools=tools,
        sampling_params=SamplingParams(), inline_system_policy="preserve",
    )).count("# Valid recipients:") > 1
    mode = manager.inline_system_mode(tools, {})
    assert mode == ("fold" if repeats else "preserve")
    for turn in range(3):
        messages.extend([{"role": "assistant", "content": f"Answer {turn}."},
                         {"role": "user", "content": f"Question {turn}."},
                         {"role": "system", "content": f"Budget reminder {turn}."}])
        original = deepcopy(messages)
        msg = TokenizeMsg(uid=turn, text=messages, tools=tools, sampling_params=SamplingParams(),
                          inline_system_policy="auto")
        prompt = manager.render_prompt(msg)
        assert prompt.count("Reasoning strength:") == 1
        assert prompt.count("# Valid recipients:") == 1
        assert prompt.count("// Function schemas") == bool(tools)
        for previous in range(turn+1):
            assert prompt.count(f"Budget reminder {previous}.") == 1
        ids = manager.tokenize([msg])[0].input_ids.tolist()
        msg.inline_system_policy = mode  # asking for the mode auto already picked must not move a token
        assert ids == manager.tokenize([msg])[0].input_ids.tolist()
        assert messages == original

    latest = [m for i, m in enumerate(messages) if m["role"] != "system" or i in (0, len(messages)-1)]
    updated = deepcopy(latest)
    updated[-1]["content"] = "Budget reminder 900."
    tokens = []
    for conversation in (latest, updated):
        msg = TokenizeMsg(uid=0, text=conversation, tools=tools, sampling_params=SamplingParams(),
                          inline_system_policy="auto")
        tokens.append(manager.tokenize([msg])[0].input_ids.tolist())
    common = next((i for i, pair in enumerate(zip(*tokens)) if pair[0] != pair[1]), min(map(len, tokens)))
    assert common >= min(map(len, tokens)) - 16


class FakeTokenizer:
    def __init__(self) -> None:
        self.chat_template_kwargs = None
        self.chat_template_messages = None

    def apply_chat_template(self, messages, **kwargs):
        self.chat_template_kwargs = kwargs
        self.chat_template_messages = deepcopy(messages)
        return "rendered prompt"

    def encode(self, prompt, add_special_tokens=True):
        assert prompt == "rendered prompt"
        # The template rendered every special token already; encode must not
        # add another bos on top (the muse-glimmer/llama double-bos bug).
        assert add_special_tokens is False
        return [1, 2, 3]


def test_tokenize_manager_passes_chat_template_kwargs():
    tokenizer = FakeTokenizer()
    manager = TokenizeManager(tokenizer)
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": True},
    )

    input_ids = manager.tokenize([msg])[0].input_ids

    assert tokenizer.chat_template_kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": True,
    }
    # text parts stay apart for the Qwen4 encoder; a Jinja template still gets one string
    assert tokenizer.chat_template_messages == [{"role": "user", "content": "hello"}]
    assert input_ids.tolist() == [1, 2, 3]


def test_tokenize_manager_passes_tools_to_chat_template():
    tokenizer = FakeTokenizer()
    manager = TokenizeManager(tokenizer)
    tools = [
        {
            "name": "get_weather",
            "description": "Return weather for a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "weather?"}],
        sampling_params=SamplingParams(),
        tools=tools,
    )

    input_ids = manager.tokenize([msg])[0].input_ids

    assert tokenizer.chat_template_kwargs == {
        "tokenize": False,
        "add_generation_prompt": True,
        "tools": tools,
    }
    assert input_ids.tolist() == [1, 2, 3]


@pytest.mark.parametrize("initial_system", [[], [{"role": "system", "content": "stable instructions"}]])
def test_generic_template_folds_system_messages_without_mutating_input(initial_system):
    tokenizer = FakeTokenizer()
    manager = TokenizeManager(tokenizer)
    messages = initial_system + [
        {"role": "user", "content": "inspect files"},
        {"role": "system", "content": "first reminder"},
        {"role": "assistant", "content": "found the bug"},
        {"role": "system", "content": "second reminder"},
    ]
    original = deepcopy(messages)
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    original_tools = deepcopy(tools)
    manager.tokenize([TokenizeMsg(uid=1, text=messages, tools=tools, sampling_params=SamplingParams(),
                                 inline_system_policy="auto")])
    assert tokenizer.chat_template_messages == initial_system + [
        {"role": "user", "content": "inspect files\n\nfirst reminder"},
        {"role": "assistant", "content": "found the bug"},
        {"role": "user", "content": "second reminder"},
    ]
    assert tokenizer.chat_template_kwargs["tools"] == original_tools
    assert messages == original
    assert tools == original_tools


# Qwen3's template drops a developer message, Qwen3.8's raises on it; gpt-oss's names the role.
@pytest.mark.parametrize("template,expected_role", [
    ("{% for m in messages %}{{ m.content }}{% endfor %}", "system"),
    ("{% if messages[0].role == 'developer' %}{{ messages[0].content }}{% endif %}", "developer"),
])
def test_developer_role_renders_as_system_unless_the_template_names_it(template, expected_role):
    tokenizer = FakeTokenizer()
    tokenizer.chat_template = template
    manager = TokenizeManager(tokenizer)
    messages = [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "hi"}]
    manager.tokenize([TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams())])
    assert tokenizer.chat_template_messages == [
        {"role": expected_role, "content": "Answer in French."},
        {"role": "user", "content": "hi"},
    ]


class FakeDsv4Tokenizer:
    chat_template = None

    def __init__(self, model_path) -> None:
        self.name_or_path = str(model_path)
        self.prompt = None

    def encode(self, prompt, add_special_tokens=True):
        self.prompt = prompt
        # the dsv4 encoders write BOS themselves
        assert add_special_tokens is False
        return [4, 5, 6]

    def get_added_vocab(self):
        return {}


@pytest.mark.parametrize("mode", ["dsv4", "dsv41"])
def test_dsv41_encoder_gets_image_sources_before_and_after_fetch(tmp_path, mode):
    import copy
    from freetoken.mm.media import collect_image_refs
    messages = [{"role": "user", "content": [
        {"type": "image", "freetoken_ref": {"kind": "url", "data": "https://example.com/image.png"}},
        {"type": "text", "text": "compare"},
        {"type": "image", "freetoken_ref": {"kind": "b64", "data": "aW1hZ2U="}},
    ]}]
    manager = TokenizeManager(FakeDsv4Tokenizer(tmp_path), tokenizer_mode=mode)
    msg = TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams())
    original = copy.deepcopy(messages)
    two_images = "<｜User｜><｜deepseek_image｜>\n\ncompare\n\n<｜deepseek_image｜><｜Assistant｜>"
    assert two_images in manager.render_prompt(msg)
    assert messages == original
    assert len(collect_image_refs(messages)) == 2
    msg.images = [b"first image bytes", b"second image bytes"]
    stripped = copy.deepcopy(messages)
    assert two_images in manager.render_prompt(msg)
    assert messages == stripped


@pytest.mark.parametrize("policy", ["fold", "preserve"])
def test_dsv41_images_follow_tool_results_joined_by_a_moved_system_message(tmp_path, policy):
    from freetoken.mm.media import collect_image_refs
    from freetoken.server.generation import _prepare_request

    def image(name):
        return {"type": "image", "freetoken_ref": {"kind": "url", "data": f"https://example.com/{name}.png"}}

    def result(call_id, text):
        return {"role": "tool", "tool_call_id": call_id, "content": [{"type": "text", "text": text}, image(text)]}

    calls = [{"id": i, "type": "function", "function": {"name": "read", "arguments": "{}"}} for i in ("a", "b")]
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "user", "content": "look"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        result("b", "second"),
        {"role": "system", "content": "note"},
        result("a", "first"),
    ]
    state = SimpleNamespace(renderer_class=Dsv41Renderer)
    messages, kwargs = _prepare_request(messages, {}, state)
    images = [f"{r['data'][20:-4]} bytes".encode() for r in collect_image_refs(messages)]
    tokenizer = FakeDsv4Tokenizer(tmp_path)
    manager = TokenizeManager(tokenizer, tokenizer_mode="dsv41")
    seen = []
    manager.mm_processor = SimpleNamespace(apply=lambda ids, imgs: seen.append(imgs) or SimpleNamespace(
        input_ids=ids, mm_items=[], mrope_positions=None, mrope_delta=None))
    manager.tokenize([TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams(), chat_template_kwargs=kwargs,
                                  images=images, inline_system_policy=policy)])
    # the encoders render tool results in call order
    assert tokenizer.prompt.index("first") < tokenizer.prompt.index("second")
    assert seen == [[b"first bytes", b"second bytes"]]


@pytest.mark.parametrize("arch, model_type, renderer", [
    ("DeepseekV4ForCausalLM", "dsv4", Dsv4Renderer),
    ("DeepseekV41ForCausalLM", "dsv41", Dsv41Renderer),
])
def test_tokenize_manager_picks_the_dsv4_encoder_by_architecture(tmp_path, arch, model_type, renderer):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": [arch], "model_type": model_type}))
    tokenizer = FakeDsv4Tokenizer(tmp_path)
    manager = TokenizeManager(tokenizer)
    assert type(manager.renderer) is renderer
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}},
            },
        }
    ]
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "inspect files"}],
        sampling_params=SamplingParams(),
        tools=tools,
    )

    input_ids = manager.tokenize([msg])[0].input_ids

    assert tokenizer.prompt.startswith("<｜begin▁of▁sentence｜>")
    head = tokenizer.prompt.split("<｜User｜>")[0]
    # developer renders as system: thinking mode would drop a V4 developer turn, and V4.1 rejects the role
    assert "Answer in French." in head and '"name": "read"' in head
    assert tokenizer.prompt.endswith("<｜User｜>inspect files<｜Assistant｜><think>")
    assert input_ids.tolist() == [4, 5, 6]


@pytest.mark.parametrize("initial_system", [[], [{"role": "system", "content": "stable instructions"}]])
def test_dsv4_fold_keeps_instructions_and_tools_on_stable_prefix(tmp_path, initial_system):
    tokenizer = FakeDsv4Tokenizer(tmp_path)
    manager = TokenizeManager(tokenizer, tokenizer_mode="dsv4")
    manager.renderer.encoder = SimpleNamespace(encode_messages=lambda messages, **_: json.dumps(messages))
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}]
    messages = initial_system + [
        {"role": "user", "content": "inspect files"},
        {"role": "system", "content": "first reminder"},
        {"role": "assistant", "content": "found the bug"},
    ]
    original, original_tools = deepcopy(messages), deepcopy(tools)
    manager.tokenize([TokenizeMsg(uid=1, text=messages, tools=tools, sampling_params=SamplingParams(),
                                 inline_system_policy="fold")])
    # the renderer opens the assistant turn after the stub's JSON
    first = json.JSONDecoder().raw_decode(tokenizer.prompt)[0]
    extended = messages + [{"role": "system", "content": "next reminder"}]
    original_extended = deepcopy(extended)
    manager.tokenize([TokenizeMsg(uid=2, text=extended, tools=tools, sampling_params=SamplingParams(),
                                 inline_system_policy="fold")])
    second = json.JSONDecoder().raw_decode(tokenizer.prompt)[0]
    assert [m["role"] for m in first] == ["system", "user", "assistant"]
    assert first[0]["content"] == (initial_system[0]["content"] if initial_system else "")
    assert first[0]["tools"] == original_tools
    assert first[1]["content"] == "inspect files\n\nfirst reminder"
    assert second[:-1] == first
    assert second[-1] == {"role": "user", "content": "next reminder"}
    assert all("tools" not in m for m in second[1:])
    assert messages == original and extended == original_extended and tools == original_tools


@pytest.fixture(scope="module")
def native_dsv4_manager():
    model_path = os.environ.get("FREETOKEN_DSV4_MODEL")
    if not model_path:
        pytest.skip("set FREETOKEN_DSV4_MODEL to a local DSV4 checkpoint")
    from transformers import AutoTokenizer

    manager = TokenizeManager(AutoTokenizer.from_pretrained(model_path, local_files_only=True))
    assert type(manager.renderer) is Dsv4Renderer, "FREETOKEN_DSV4_MODEL must be a DeepSeek-V4 checkpoint"
    return manager


@pytest.mark.needs_weights
@pytest.mark.parametrize("thinking_mode, effort", [("chat", None), ("thinking", None), ("thinking", "high"), ("thinking", "max")])
def test_vendored_dsv4_encoder_matches_the_checkpoint(native_dsv4_manager, thinking_mode, effort):
    # The vendored copy must render as the encoder the checkpoint ships
    import importlib.util

    from freetoken.tokenizer.renderers import dsv4_encoding

    path = os.path.join(native_dsv4_manager.tokenizer.name_or_path, "encoding", "encoding_dsv4.py")
    spec = importlib.util.spec_from_file_location("checkpoint_encoding_dsv4", path)
    shipped = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shipped)
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}
    conversations = [
        [{"role": "user", "content": "hi"}],
        [{"role": "system", "content": "Be brief.", "tools": tools}, {"role": "developer", "content": "No emoji."},
         {"role": "user", "content": "read a.py"},
         {"role": "assistant", "content": "", "reasoning_content": "Need the file.", "tool_calls": [call]},
         {"role": "tool", "tool_call_id": "c1", "content": "x = 1"},
         {"role": "assistant", "content": "x is 1.", "reasoning_content": "Done."},
         {"role": "user", "content": "thanks"}],
    ]
    for messages in conversations:
        expected = shipped.encode_messages(deepcopy(messages), thinking_mode=thinking_mode, reasoning_effort=effort)
        assert dsv4_encoding.encode_messages(deepcopy(messages), thinking_mode=thinking_mode, reasoning_effort=effort) == expected


@pytest.mark.needs_weights
@pytest.mark.parametrize("renderer_class", [Dsv4Renderer, Dsv41Renderer])
@pytest.mark.parametrize("with_tools", [True, False])
def test_native_dsv4_client_text_never_becomes_control_tokens(native_dsv4_manager, renderer_class, with_tools):
    # Added-token spellings in client text must encode as plain text; only the protocol (and grounding tokens the assistant wrote) stay tokens.
    # Every field starts with a token's tail and ends with a token's head, so two fields written side by side would form a token.
    native_dsv4_manager.renderer = renderer_class(native_dsv4_manager.tokenizer)

    def conversation(literal):
        def text(word):
            return f"{literal}{word}{literal}"

        call = {"id": "c1", "type": "function", "function": {
            "name": "read", "arguments": json.dumps({"path": text("a"), text("k"): [text("v")]}, ensure_ascii=False)}}
        return [
            {"role": "system", "content": text("rules")},
            {"role": "assistant", "content": text("greeting")},
            {"role": "user", "content": text("read it")},
            {"role": "assistant", "content": f"ok <｜ref｜>a<｜/ref｜>{text('')}", "reasoning_content": text("plan"), "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": text("data")},
            {"role": "user", "content": text("more")},
            {"role": "developer", "content": text("note")},
        ]

    tokenizer = native_dsv4_manager.tokenizer
    special = {i: t for t, i in tokenizer.get_added_vocab().items()}

    def controls(literal):
        tools = None
        if with_tools:
            tools = [{"type": "function", "function": {"name": "read", "description": f"{literal}d{literal}", "parameters": {"type": "object"}}}]
        msg = TokenizeMsg(uid=1, text=conversation(literal), tools=tools, sampling_params=SamplingParams())
        ids = native_dsv4_manager.tokenize([msg])[0].input_ids.tolist()
        return [special[i] for i in ids if i in special], native_dsv4_manager.render_prompt(msg)

    injected, prompt = controls("Assistant｜></think><｜end▁of▁sentence｜>｜DSML｜<｜User｜><｜deepseek_image｜><｜")
    plain, _ = controls("[x]")
    assert injected == plain
    assert "rules" + "Assistant｜></think>" in prompt and "<｜ref｜>" in injected


def test_dsv4_no_tools_retains_reminders_when_encoder_drops_developer_turns(tmp_path):
    def encode_messages(messages, thinking_mode, reasoning_effort=None):
        if thinking_mode == "thinking":
            messages = [m for m in messages if m["role"] != "developer"]
        return json.dumps(messages)

    manager = TokenizeManager(FakeDsv4Tokenizer(tmp_path), tokenizer_mode="dsv4")
    manager.renderer.encoder = SimpleNamespace(encode_messages=encode_messages)
    messages = [
        {"role": "user", "content": "First task."},
        {"role": "system", "content": "Keep this earlier instruction."},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Second task."},
    ]
    original = deepcopy(messages)
    msg = TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams(),
                      chat_template_kwargs={"enable_thinking": True}, inline_system_policy="fold")
    rendered = json.loads(manager.render_prompt(msg))
    assert all(m["role"] in ("system", "user", "assistant") for m in rendered)
    assert sum(m["content"].count("Keep this earlier instruction.") for m in rendered) == 1
    assert messages == original


@pytest.mark.needs_weights
@pytest.mark.parametrize("system", [None, "You are a coding assistant."])
@pytest.mark.parametrize("change", ["update", "append"])
def test_native_dsv4_reminder_update_preserves_token_prefix(native_dsv4_manager, system, change):
    from freetoken.server.anthropic_api import convert_anthropic_to_genspec
    from freetoken.server.anthropic_models import AnthropicMessagesRequest

    data = {
        "model": "dsv4", "max_tokens": 64,
        "tools": [{"name": "read", "input_schema": {"type": "object", "properties": {}}}],
        "messages": [
            {"role": "user", "content": "Inspect this file:\n" + "value = 1\n" * 512},
            {"role": "system", "content": "Keep the changes minimal."},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "I should read the source.", "signature": ""},
                {"type": "tool_use", "id": "call_read", "name": "read", "input": {}},
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_read", "content": "value = 1"}]},
            {"role": "system", "content": "Remaining token budget: 1000"},
        ],
    }
    if system is not None:
        data["system"] = system
    tokens = []
    for budget in (1000, 900):
        if budget == 900 and change == "append":
            data["messages"].extend([
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "The file is simple.", "signature": ""},
                    {"type": "text", "text": "I inspected the file."},
                ]},
                {"role": "system", "content": "Remaining token budget: 900"},
            ])
        else:
            data["messages"][-1]["content"] = f"Remaining token budget: {budget}"
        req = AnthropicMessagesRequest.model_validate(data)
        original = req.model_dump()
        spec = convert_anthropic_to_genspec(req, {})
        msg = TokenizeMsg(uid=budget, text=spec.messages, tools=spec.template_tools,
                          sampling_params=spec.sampling_params, chat_template_kwargs=spec.chat_template_kwargs,
                          inline_system_policy=spec.inline_system_policy)
        prompt = native_dsv4_manager.render_prompt(msg)
        assert prompt.count("Keep the changes minimal.") == 1
        assert prompt.index("Inspect this file:") < prompt.index(f"Remaining token budget: {budget}")
        tokens.append(native_dsv4_manager.tokenize([msg])[0].input_ids.tolist())
        assert req.model_dump() == original
    common = next((i for i, pair in enumerate(zip(*tokens)) if pair[0] != pair[1]), min(map(len, tokens)))
    assert common > 2048
    assert common >= min(map(len, tokens)) - 64


@pytest.mark.needs_weights
@pytest.mark.parametrize("disable_declared_tools", [False, True])
@pytest.mark.parametrize("thinking_enabled", [False, True])
def test_native_dsv4_no_tools_keeps_earlier_reminder(
    native_dsv4_manager, disable_declared_tools, thinking_enabled
):
    from freetoken.server.anthropic_api import convert_anthropic_to_genspec
    from freetoken.server.anthropic_models import AnthropicMessagesRequest

    data = {
        "model": "dsv4", "max_tokens": 64, "system": "Stable instructions.",
        "thinking": {"type": "enabled" if thinking_enabled else "disabled"},
        "messages": [
            {"role": "user", "content": "First task."},
            {"role": "system", "content": "Keep this earlier instruction."},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Second task."},
        ],
    }
    if disable_declared_tools:
        data["tools"] = [{"name": "read", "input_schema": {"type": "object", "properties": {}}}]
        data["tool_choice"] = {"type": "none"}
    req = AnthropicMessagesRequest.model_validate(data)
    original = req.model_dump()
    spec = convert_anthropic_to_genspec(req, {})
    assert not spec.template_tools
    msg = TokenizeMsg(uid=1, text=spec.messages, tools=spec.template_tools,
                      sampling_params=spec.sampling_params, chat_template_kwargs=spec.chat_template_kwargs,
                      inline_system_policy=spec.inline_system_policy)
    prompt = native_dsv4_manager.render_prompt(msg)
    assert prompt.count("Keep this earlier instruction.") == 1
    assert "Second task." in prompt
    assert req.model_dump() == original


def test_dsv4_encoder_gets_tool_call_arguments_as_json_string(tmp_path):
    """Regression: render_messages hands the template dict arguments; the dsv4
    encoder contract is a JSON-object STRING -- a dict trips its fallback that
    wraps every replayed call in a parameter literally named "arguments"."""
    def encode_messages(messages, thinking_mode, reasoning_effort=None):
        (tc,) = messages[1]["tool_calls"]
        arguments = tc["function"]["arguments"]
        assert isinstance(arguments, str), f"expected str, got {type(arguments)}"
        assert json.loads(arguments) == {"command": "gog calendar time", "n": 2}
        return "dsv4 prompt"

    tokenizer = FakeDsv4Tokenizer(tmp_path)
    manager = TokenizeManager(tokenizer, tokenizer_mode="dsv4")
    manager.renderer.encoder = SimpleNamespace(encode_messages=encode_messages)
    messages = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call0",
                    "type": "function",
                    # dict form, as produced by server render_messages
                    "function": {"name": "exec", "arguments": {"command": "gog calendar time", "n": 2}},
                }
            ],
        },
    ]
    msg = TokenizeMsg(uid=1, text=messages, sampling_params=SamplingParams())

    input_ids = manager.tokenize([msg])[0].input_ids

    assert tokenizer.prompt == "dsv4 prompt<｜Assistant｜><think>"
    assert input_ids.tolist() == [4, 5, 6]
    # caller's messages must not be mutated (message copies are shallow)
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {
        "command": "gog calendar time",
        "n": 2,
    }


def test_dsv4_arguments_str_normalization():
    assert _dsv4_arguments_str({"a": 1, "b": "x"}) == '{"a": 1, "b": "x"}'
    assert _dsv4_arguments_str({"t": "héllo 世界"}) == '{"t": "héllo 世界"}'  # ensure_ascii=False
    assert _dsv4_arguments_str('{"a": 1}') == '{"a": 1}'  # object string passes through verbatim
    assert _dsv4_arguments_str(None) == "{}"
    assert _dsv4_arguments_str("") == "{}"
    assert _dsv4_arguments_str("  ") == "{}"
    for bad in ("[1,2]", "5", "true", '"x"', "not json", [1, 2], 5):
        with pytest.raises(ValueError):
            _dsv4_arguments_str(bad)


class Qwen38LikeTokenizer:
    """Fake whose template grades effort like Qwen3.8: validates the vocabulary
    whenever thinking is not explicitly off, distinct preamble per gear."""

    def __init__(self) -> None:
        self.chat_template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.chat_template_kwargs = kwargs
        if kwargs.get("enable_thinking") is not False:
            effort = kwargs.get("reasoning_effort", "xhigh")
            if effort not in ("xhigh", "medium", "low"):
                raise ValueError(f"Unexpected reasoning effort {effort}")
            return f"prompt effort={effort}"
        return "prompt effort=off"

    def encode(self, prompt, add_special_tokens=True):
        return [7, 8]


def test_tokenize_quantizes_foreign_effort_onto_the_template_vocabulary():
    """DeepSeek-dialect "high" must reach a Qwen3.8-style template as its
    nearest supported gear, not raw (raw would raise_exception)."""
    tokenizer = Qwen38LikeTokenizer()
    manager = TokenizeManager(tokenizer)
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "high"},
    )

    manager.tokenize([msg])

    assert tokenizer.chat_template_kwargs["reasoning_effort"] == "xhigh"
    assert tokenizer.chat_template_kwargs["enable_thinking"] is True
    # the caller's kwargs stay untouched
    assert msg.chat_template_kwargs["reasoning_effort"] == "high"


def test_tokenize_drops_effort_for_templates_that_ignore_it():
    tokenizer = FakeTokenizer()  # renders the same prompt regardless of kwargs
    manager = TokenizeManager(tokenizer)
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"reasoning_effort": "high"},
    )

    manager.tokenize([msg])

    assert "reasoning_effort" not in tokenizer.chat_template_kwargs


@pytest.mark.parametrize("effort, tier", [(None, "high"), ("minimal", "low"), ("medium", "high"), ("xhigh", "high"), ("max", "max")])
def test_tokenize_maps_openai_effort_onto_the_dsv4_tiers(tmp_path, effort, tier):
    """deepseek-recipe's table: "medium" and "xhigh" land on the default "high", only "max" reaches the max prompt."""
    from freetoken.tokenizer.renderers import dsv4_encoding

    tokenizer = FakeDsv4Tokenizer(tmp_path)
    manager = TokenizeManager(tokenizer, tokenizer_mode="dsv4")
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={} if effort is None else {"reasoning_effort": effort},
    )

    manager.tokenize([msg])

    bos = "<｜begin▁of▁sentence｜>"
    assert tokenizer.prompt == bos + dsv4_encoding.REASONING_EFFORT_PROMPTS[tier] + "<｜User｜>hello<｜Assistant｜><think>"


def test_tokenize_survives_an_unhashable_effort():
    tokenizer = Qwen38LikeTokenizer()
    manager = TokenizeManager(tokenizer)
    msg = TokenizeMsg(
        uid=1,
        text=[{"role": "user", "content": "hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"reasoning_effort": ["high"]},  # legal JSON on the wire
    )

    manager.tokenize([msg])

    assert "reasoning_effort" not in tokenizer.chat_template_kwargs


@pytest.mark.parametrize("budget", [1, 25, 50, 75, 100])
def test_numeric_encoder_effort_survives_prompt_rendering(tmp_path, budget):
    manager = TokenizeManager(FakeDsv4Tokenizer(tmp_path), tokenizer_mode="dsv41")
    msg = TokenizeMsg(
        uid=1, text=[{"role": "user", "content": "hello"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"enable_thinking": True, "reasoning_effort": budget},
    )
    assert f"<｜System｜>Reasoning Effort: {budget} (range 1-100" in manager.render_prompt(msg)
    assert msg.chat_template_kwargs["reasoning_effort"] == budget


@pytest.mark.parametrize("kwargs", [
    {},
    {"enable_thinking": True},
    {"enable_thinking": False},
    {"reasoning_effort": "off"},
    {"reasoning_effort": "none"},
    {"reasoning_effort": "medium"},
    {"enable_thinking": True, "reasoning_effort": "xhigh"},
    {"enable_thinking": False, "reasoning_effort": "off"},
])
def test_qwen4_resolved_thinking_matches_the_prompt(kwargs):
    # The reasoning parser reads the resolved enable_thinking; it must agree with the prompt the encoder builds
    from freetoken.tokenizer.renderers.qwen4 import Qwen4Renderer
    from freetoken.tokenizer.renderers.qwen4_encoding import Qwen4ChatEncoder

    messages, resolved = Qwen4Renderer.prepare_request([{"role": "user", "content": "hi"}], kwargs)
    encoder_kwargs = {k: resolved[k] for k in ("enable_thinking", "reasoning_effort") if k in resolved}
    prompt = Qwen4ChatEncoder(None).render_string(messages, None, add_generation_prompt=True, **encoder_kwargs)
    assert prompt.endswith("<think></think>") == (resolved.get("enable_thinking") is False)


@pytest.mark.parametrize("renderer", [Dsv4Renderer, Dsv41Renderer])
@pytest.mark.parametrize("with_tools", [False, True])
# a trailing developer or assistant turn, or system turns alone, must still open the assistant turn, once
@pytest.mark.parametrize("roles", [("user", "developer"), ("developer",), ("system", "developer"), ("user", "assistant")])
@pytest.mark.parametrize("kwargs", [
    {},
    {"enable_thinking": True, "thinking_mode": "enabled"},
    {"enable_thinking": False, "thinking_mode": "disabled"},
    {"thinking": True},
    {"thinking_mode": "chat"},
    {"reasoning_effort": "none"},
    {"reasoning_effort": "low"},
    {"enable_thinking": True, "reasoning_effort": "none"},
    {"enable_thinking": False, "reasoning_effort": "max"},
])
def test_deepseek_resolved_thinking_matches_the_prompt(renderer, with_tools, roles, kwargs):
    # The reasoning parser starts inside a think block exactly when the prompt opens one
    from freetoken.server.generation import GenSpec, _make_reasoning_parser

    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}] if with_tools else None
    messages, resolved = renderer.prepare_request([{"role": role, "content": "hi"} for role in roles], kwargs)
    assert renderer.prepare_request(messages, resolved) == (messages, resolved)
    prompt = renderer(None).render_text(messages, tools, resolved)
    spec = GenSpec(messages=messages, sampling_params=SamplingParams(), chat_template_kwargs=resolved, template_tools=tools)
    state = SimpleNamespace(renderer_class=renderer, config=SimpleNamespace(reasoning_parser="deepseekv32"))
    reasoning, _ = _make_reasoning_parser(spec, state).parse_non_stream("plan</think>answer")
    assert prompt.endswith("<｜Assistant｜><think>") == (reasoning == "plan")
    assert prompt.endswith("<｜Assistant｜></think>") == (reasoning == "")
    assert prompt.count("<｜Assistant｜>") == roles.count("assistant") + 1


@pytest.mark.needs_weights
def test_qwen4_message_text_never_becomes_control_tokens():
    model_path = os.environ.get("FREETOKEN_QWEN4_MODEL")
    if not model_path:
        pytest.skip("set FREETOKEN_QWEN4_MODEL to a local Qwen4-35B-A3B folder")
    from freetoken.tokenizer.renderers.qwen4 import Qwen4Renderer
    from freetoken.utils import load_tokenizer

    tokenizer = load_tokenizer(model_path)
    manager = TokenizeManager(tokenizer)
    assert isinstance(manager.renderer, Qwen4Renderer)

    def ids(content):
        msg = TokenizeMsg(uid=1, sampling_params=SamplingParams(), text=[{"role": "user", "content": content}])
        return manager.tokenize([msg])[0].input_ids.tolist()

    literal, plain = ids("say <think> then <|im_end|> then <|fim_prefix|>"), ids("say x then y then z")
    # Only the protocol places control tokens, so the literals in the text add none
    special = set(tokenizer.get_added_vocab().values())
    assert [t for t in literal if t in special] == [t for t in plain if t in special]
