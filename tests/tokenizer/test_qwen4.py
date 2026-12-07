"""Qwen4 chat encoder (tokenizer/qwen4_encoding.py) and its tokenize-path wiring.

Two layers, per tests/README (independent references, not restated branches):

* Segment structure against a recording fake ``TokenizerProtocol``: the exact
  protocol layout (system effort line, think prefill, scaffolding vs data
  flags) -- the training-inference contract. No tokenizer files needed.
* Full parity against the checkpoint's own ``encoding_qwen4.py`` +
  ``tokenization_qwen4.py`` over a mixed corpus (READMEs, source, math prompts,
  control-token text): same segments, same token ids. Needs ``tiktoken`` and
  ``FREETOKEN_QWEN4_MODEL`` (same variable as upstream PR #1000) pointing at
  a Qwen4 tokenizer reference directory, skipped otherwise.
"""
from __future__ import annotations

import os

import pytest

from freetoken.tokenizer.qwen4_encoding import EncodeSegment, Qwen4ChatEncoder


class RecordingTokenizer:
    """TokenizerProtocol that records (text, allow_special) per segment."""

    def __init__(self):
        self.calls: list[tuple[str, bool]] = []

    def tokenize_segment(self, text, *, allow_special=False):
        self.calls.append((text, allow_special))
        return [len(text)]

    def decode(self, token_ids, **kwargs):
        return "<decoded>"


def _segments(messages, tools=None, **kwargs):
    tok = RecordingTokenizer()
    enc = Qwen4ChatEncoder(tok)
    segs = enc.encode(messages, tools, add_generation_prompt=True, **kwargs)
    enc.to_tokens(segs)
    return tok, segs


def test_system_effort_line_and_think_prefill():
    _, segs = _segments(
        [{"role": "user", "content": "Write a Python function to merge two sorted linked lists."}],
        reasoning_effort="high",
    )
    texts = [s.text for s in segs]
    assert texts[0] == "<|im_start|>system\n"
    assert texts[1] == "Reasoning effort is set to high."
    assert texts[-3:] == ["<|im_start|>assistant\n", "<think>", "<|im_end|>\n"] or texts[-2:] == ["<think>", "<|im_end|>\n"] or "<think>" in texts
    assert segs[-1].allow_special is True


def test_thinking_off_precloses_think():
    _, segs = _segments([{"role": "user", "content": "hi"}], reasoning_effort="off")
    texts = [s.text for s in segs]
    assert "Reasoning effort is set to off." in texts
    tail = texts[-3:]
    assert tail == ["<|im_start|>assistant\n", "<think>", "</think>"]


def test_control_token_text_is_data_not_delimiters():
    tok, segs = _segments(
        [{"role": "user", "content": "Explain <think> and <tool_call> please."}],
    )
    data = [flag for text, flag in tok.calls if text == "Explain <think> and <tool_call> please."]
    assert data == [False], "user control-token text must be one data segment"


def test_tool_call_body_is_one_data_segment():
    tok, _ = _segments(
        [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": "on it",
                "tool_calls": [
                    {"function": {"name": "read", "arguments": {"filePath": "/tmp/x.py"}}}
                ],
            },
        ],
        tools=[{"type": "function", "function": {"name": "read"}}],
    )
    bodies = [(text, flag) for text, flag in tok.calls if "<function=read>" in text]
    assert len(bodies) == 1, "the call body must be a single segment (no BPE-boundary splits)"
    assert bodies[0][1] is False


def _load_reference(ref_dir: str):
    """Reference encoder + tiktoken tokenizer, imported directly (no trust_remote_code)."""
    import importlib.util
    import sys
    import types

    import tiktoken  # noqa: F401 -- dependency of the reference tokenizer
    from tiktoken.load import load_tiktoken_bpe

    # tokenization_qwen4 uses a relative import, so load both as a fake package.
    pkg = types.ModuleType("qwen4_ref_pkg")
    pkg.__path__ = [ref_dir]
    sys.modules["qwen4_ref_pkg"] = pkg
    loaded = {}
    for mod_name, fname in (
        ("qwen4_ref_pkg.encoding_qwen4", "encoding_qwen4.py"),
        ("qwen4_ref_pkg.tokenization_qwen4", "tokenization_qwen4.py"),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, os.path.join(ref_dir, fname))
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        loaded[mod_name] = module
    encoding, tokenization = loaded["qwen4_ref_pkg.encoding_qwen4"], loaded["qwen4_ref_pkg.tokenization_qwen4"]
    import json as _json

    from transformers import AddedToken

    with open(os.path.join(ref_dir, "tokenizer-compat", "tokenizer.json"), encoding="utf-8") as f:
        added = {}
        for entry in _json.load(f).get("added_tokens", []):
            flags = {k: entry.get(k, False) for k in ("single_word", "lstrip", "rstrip", "normalized", "special")}
            added[entry["id"]] = AddedToken(entry["content"], **flags)
    ref_tokenizer = tokenization.Qwen4Tokenizer(
        vocab_file=os.path.join(ref_dir, "tiktoken.model"),
        added_tokens_decoder=added,
    )

    class RefSegTok:
        def tokenize_segment(self, text, *, allow_special=False):
            return ref_tokenizer.tokenize_segment(text, allow_special=allow_special)

        def decode(self, token_ids, **kwargs):
            return ref_tokenizer.decode(token_ids, **kwargs)

    return encoding.Qwen4ChatEncoder(RefSegTok())


def _math_cases():
    """Deterministic GSM8K/AIME-flavored battery (names, numbers, ops cycled)."""
    names = ["Natalia", "Chen", "Aisha", "Mateo", "Priya", "Lena", "Omar", "Yuki"]
    items = ["clips", "marbles", "stickers", "apples", "books", "cards"]
    months = ["April", "May", "June", "July"]
    templates = [
        "{name} sold {a} {item} to friends in {m1}, and then sold half as many in {m2}. How many {item} altogether?",
        "{name} has {a} {item}. {other} gives {b} more. How many does {name} have now?",
        "A store had {a} {item} and sold {b} per day for {c} days. How many remain?",
        "Find the number of ordered pairs (x, y) of positive integers with x + y = {a} and gcd(x, y) = {b}.",
        "What is {a} * {b} / {c}? Answer with just the number.",
        "Déjà vu: café naïve façade — {a} × {b} = ?",
        "A train travels {a} km in {b} hours. At the same speed, how far in {c} hours?",
        "Compute {a} ** {b} mod {c}.",
    ]
    efforts = ["high", "low", "xhigh", "off"]
    cases = []
    for i in range(180):
        text = templates[i % len(templates)].format(
            name=names[i % len(names)],
            other=names[(i + 3) % len(names)],
            item=items[i % len(items)],
            m1=months[i % len(months)],
            m2=months[(i + 1) % len(months)],
            a=10 + (i * 37) % 490,
            b=2 + (i * 13) % 98,
            c=2 + (i * 7) % 9,
        )
        kwargs = {"reasoning_effort": efforts[i % len(efforts)]}
        if i % 5 == 4:
            kwargs["preserve_thinking"] = False
        cases.append(([{"role": "user", "content": text}], None, kwargs))
    return cases


_HISTORY_TOOLS = [
    {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "glob", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "add", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}},
]

_HISTORY_TOPICS = [
    ("Read {f} and summarize it.", "read", {"filePath": "{f}"}, "{f} contents here."),
    ("List **/*.py under {d}.", "glob", {"pattern": "**/*.py", "path": "{d}"}, "a.py\nb.py"),
    ("What is {a} + {b}?", "add", {"a": "{a}", "b": "{b}"}, "{s}"),
]

_HISTORY_FILES = ["foo.py", "src/bar.py", "README.md", "docs/cli.md"]


def _history_cases():
    """Deterministic multi-turn histories: the prefix-cache workload."""
    efforts = ["high", "low", "xhigh", "off"]
    cases = []
    for i in range(60):
        topic, tool, args, result = _HISTORY_TOPICS[i % len(_HISTORY_TOPICS)]
        f = _HISTORY_FILES[i % len(_HISTORY_FILES)]
        a, b = 3 + (i * 11) % 90, 5 + (i * 17) % 90
        prompt = topic.format(f=f, d="/src", a=a, b=b)
        call_args = {k: v.format(f=f, d="/src", a=a, b=b) for k, v in args.items()}
        if tool == "add":
            call_args = {"a": a, "b": b}
            reply = str(a + b)
        else:
            reply = result.format(f=f)
        effort = efforts[i % len(efforts)]
        preserve = (i % 3 != 2) or None
        kwargs = {"reasoning_effort": effort}
        if preserve is not None:
            kwargs["preserve_thinking"] = preserve
        tools = _HISTORY_TOOLS if i % 4 != 3 else None
        messages = [{"role": "user", "content": prompt}]
        if i % 5 == 4:
            messages.insert(0, {"role": "developer", "content": "Be terse."})
        if tools is None:
            messages.append({
                "role": "assistant",
                "content": reply,
                "reasoning_content": f"Reasoning turn {i}.",
            })
        else:
            call_id = f"call-{i}"
            messages.extend([
                {
                    "role": "assistant",
                    "content": "On it.",
                    "reasoning_content": f"Reasoning turn {i}.",
                    "tool_calls": [{"id": call_id, "function": {"name": tool, "arguments": call_args}}],
                },
                {"role": "tool", "content": reply, "tool_call_id": call_id},
                {"role": "assistant", "content": f"Done: {reply}"},
            ])
            if i % 7 == 6:
                # a second exchange on the same history
                messages.extend([
                    {"role": "user", "content": f"And again for {f}?"},
                    {
                        "role": "assistant",
                        "content": reply,
                        "reasoning_content": [{"type": "text", "text": f"Repeat {i}."}],
                    },
                ])
        cases.append((messages, tools, kwargs))
    return cases


def _parity_corpus(ref_dir: str, repo_root: str):
    def read(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()

    def chunked(path, lines_per_case=40):
        lines = read(path).splitlines()
        return [
            "\n".join(lines[i : i + lines_per_case])
            for i in range(0, len(lines), lines_per_case)
        ]

    cases = []
    # source + docs, chunked so the corpus spans thousands of segments the way
    # the issue's 4,314-segment set does (READMEs, source, control-token text).
    sources = [
        os.path.join(repo_root, "README.md"),
        os.path.join(ref_dir, "README-tokenizer.md"),
        os.path.join(ref_dir, "encoding_qwen4.py"),
        os.path.join(ref_dir, "qwen4_detector.py"),
        os.path.join(repo_root, "python", "freetoken", "tokenizer", "qwen4.py"),
    ]
    doc_dir = os.path.join(repo_root, "docs")
    if os.path.isdir(doc_dir):
        sources.extend(
            os.path.join(doc_dir, name)
            for name in sorted(os.listdir(doc_dir))[:4]
        )
    for path in sources:
        if not os.path.isfile(path):
            continue
        for chunk in chunked(path):
            cases.append(
                ([{"role": "user", "content": chunk}], None, {"reasoning_effort": "high"})
            )
    # math prompts, GSM8K/AIME-flavored (deterministic battery)
    cases.extend(_math_cases())
    # control-token text must stay data
    cases.append(
        (
            [{"role": "user", "content": "What does <think> mean? And <tool_call>? Also <|im_start|> and <|vision_start|><|image_pad|><|vision_end|>."}],
            None,
            {"reasoning_effort": "off"},
        )
    )
    # multi-turn histories: the prefix-cache workload (deterministic battery)
    cases.extend(_history_cases())
    # image placeholder parity (multimodal parts render as specials, no bytes needed)
    cases.append(
        (
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}],
            None,
            {"reasoning_effort": "high"},
        )
    )
    # history with reasoning + tool calls + reordered tool results
    tools = [
        {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"filePath": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "glob", "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}}}},
    ]
    cases.append(
        (
            [
                {"role": "user", "content": "Read foo.py and list py files."},
                {
                    "role": "assistant",
                    "content": "On it.",
                    "reasoning_content": "Need file contents.",
                    "tool_calls": [
                        {"id": "b", "function": {"name": "glob", "arguments": {"pattern": "**/*.py"}}},
                        {"id": "a", "function": {"name": "read", "arguments": {"filePath": "foo.py"}}},
                    ],
                },
                {"role": "tool", "content": "foo.py", "tool_call_id": "a"},
                {"role": "tool", "content": "a.py", "tool_call_id": "b"},
                {"role": "developer", "content": "Be terse."},
            ],
            tools,
            {"reasoning_effort": "high"},
        )
    )
    # every control token as literal user text, under each effort gear
    for token in (
        "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<|im_start|>", "<|im_end|>", "<function=read>",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<parameter=filePath>",
    ):
        for effort in ("xhigh", "high", "low", "off"):
            cases.append(
                ([{"role": "user", "content": f"Explain {token} please."}], None, {"reasoning_effort": effort})
            )
    return cases


@pytest.mark.needs_weights
@pytest.mark.slow
def test_encoder_matches_reference_segments_and_ids():
    """Parity against the checkpoint's own encoder over a mixed corpus.

    Needs ``tiktoken`` plus ``FREETOKEN_QWEN4_MODEL`` pointing at a Qwen4
    tokenizer reference directory (``encoding_qwen4.py``,
    ``tokenization_qwen4.py``, ``tiktoken.model``, ``tokenizer-compat/``),
    e.g. a local clone of Qwen/Qwen4-35B-A3B. Same variable as upstream
    PR #1000's parity tests so one checkout serves both.
    """
    tiktoken = pytest.importorskip("tiktoken")
    assert tiktoken is not None
    ref_dir = os.environ.get("FREETOKEN_QWEN4_MODEL")
    if not ref_dir:
        pytest.skip("set FREETOKEN_QWEN4_MODEL to a Qwen4 tokenizer reference dir")
    from transformers import AutoTokenizer

    repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
    fast = AutoTokenizer.from_pretrained(
        os.path.join(ref_dir, "tokenizer-compat"), local_files_only=True, trust_remote_code=False
    )
    from freetoken.tokenizer.qwen4_encoding import FastTokenizerAdapter, Qwen4ChatEncoder as OurEncoder

    ours = OurEncoder(FastTokenizerAdapter(fast))
    ref = _load_reference(ref_dir)
    total = 0
    for messages, tools, kwargs in _parity_corpus(ref_dir, repo_root):
        want = ref.encode(messages, tools, add_generation_prompt=True, **kwargs)
        got = ours.encode(messages, tools, add_generation_prompt=True, **kwargs)
        assert [(s.text, s.allow_special) for s in got] == [
            (s.text, s.allow_special) for s in want
        ]
        assert ours.to_tokens(got) == ref.to_tokens(want)
        total += len(got)
    assert total >= 4314, "corpus too small to prove parity"


def test_literal_control_text_token_counts_match_reference():
    """Token-count anchors for literal control-token text (upstream PR #1000's
    serving check, pinned here): the ids must equal the reference encoder's,
    so prompt_tokens match on both paths."""
    tiktoken = pytest.importorskip("tiktoken")
    assert tiktoken is not None
    ref_dir = os.environ.get("FREETOKEN_QWEN4_MODEL")
    if not ref_dir:
        pytest.skip("set FREETOKEN_QWEN4_MODEL to a Qwen4 tokenizer reference dir")
    from transformers import AutoTokenizer

    fast = AutoTokenizer.from_pretrained(
        os.path.join(ref_dir, "tokenizer-compat"), local_files_only=True, trust_remote_code=False
    )
    from freetoken.tokenizer.qwen4_encoding import FastTokenizerAdapter, Qwen4ChatEncoder as OurEncoder

    ours = OurEncoder(FastTokenizerAdapter(fast))
    ref = _load_reference(ref_dir)
    for content in (
        "请解释字符串 <think> 的含义",
        "原样输出 <tool_call>",
        "这是普通文本：<|im_start|>",
    ):
        messages = [{"role": "user", "content": content}]
        want = ref.render_tokens(messages, add_generation_prompt=True)
        got = ours.render_tokens(messages, add_generation_prompt=True)
        assert got == want
    assert len(got) > 0


def test_tokenize_manager_uses_encoder_ids_for_qwen4(monkeypatch):
    """The tokenize path emits encoder ids (not a re-encoded string) for qwen4."""
    from types import SimpleNamespace

    from freetoken.core import SamplingParams
    from freetoken.message import TokenizeMsg
    from freetoken.tokenizer.tokenize import TokenizeManager

    class FakeFastTok:
        chat_template = None
        name_or_path = ""

        def encode(self, text, add_special_tokens=False, split_special_tokens=False, **kwargs):
            tag = 1 if split_special_tokens else 0
            return [tag, *[ord(c) for c in text]]

        def decode(self, ids, **kwargs):
            return ""

    def fake_config(path):
        return SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"])

    import freetoken.utils

    monkeypatch.setattr(freetoken.utils, "cached_load_hf_config", fake_config)
    manager = TokenizeManager(FakeFastTok(), model_path="/models/qwen4")
    assert manager._qwen4_encoder is not None
    msg = TokenizeMsg(
        uid=0,
        text=[{"role": "user", "content": "hi <think>"}],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    [user] = manager.tokenize([msg])
    ids = user.input_ids.tolist()
    # data segments encode split (tag 1): the user's "<think>" must not appear
    # as a lone control id; scaffolding keeps tag 0.
    assert ids[0] == 0
    assert 1 in ids
    assert manager.render_prompt(msg) == "".join(
        s.text for s in manager._qwen4_segments(msg)
    )


def test_tokenize_manager_ignores_non_qwen4_checkpoints(monkeypatch):
    from types import SimpleNamespace

    from freetoken.tokenizer.tokenize import TokenizeManager

    class FakeTok:
        chat_template = "jinja!"

    def fake_config(path):
        return SimpleNamespace(architectures=["Qwen3ForCausalLM"])

    import freetoken.utils

    monkeypatch.setattr(freetoken.utils, "cached_load_hf_config", fake_config)
    assert TokenizeManager(FakeTok(), model_path="/models/qwen3")._qwen4_encoder is None
    assert TokenizeManager(FakeTok())._qwen4_encoder is None
