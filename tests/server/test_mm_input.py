"""Image input plumbing: content-part rendering, ref collection, fetch, and the gate.

No GPU and no model checkpoint: everything here is pure frontend logic."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from freetoken.mm.media import collect_image_refs, fetch_image_bytes, image_reject_reason
from freetoken.server.generation import GenerationError, render_messages
from freetoken.server.stats import derive_model_card

PNG = base64.b64encode(b"fakepng").decode()


def _config(**overrides):
    fields = dict(
        model_path="/nonexistent", allowed_media_domains="", allowed_local_media_path="",
        served_model_name="unit-model", max_seq_len=8192, model_config=SimpleNamespace(),
    )
    text_model_only = overrides.pop("text_model_only", False)
    serves_images = overrides.pop("vision_enabled", False)
    mm = SimpleNamespace(
        text_model_only=text_model_only,
        disabled_encoders=frozenset({"vision", "audio"}) if text_model_only else frozenset(),
    )
    return SimpleNamespace(mm=mm, served_modalities=frozenset({"image"}) if serves_images else frozenset(), **{**fields, **overrides})


def test_image_url_part_becomes_template_image_part():
    msgs = render_messages(
        [{"role": "user", "content": [
            {"type": "text", "text": "hi"},
            {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
        ]}]
    )
    content = msgs[0]["content"]
    assert isinstance(content, list)
    assert content[1]["type"] == "image"
    refs = collect_image_refs(msgs)
    assert refs == [{"kind": "url", "data": "https://x/y.png"}]
    # refs are popped; the template-facing part stays
    assert msgs[0]["content"][1] == {"type": "image"}
    assert collect_image_refs(msgs) == []


def test_collect_refs_preserves_prompt_order():
    msgs = render_messages(
        [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "u1"}}]},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "u2"}},
                {"type": "image_url", "image_url": {"url": "u3"}},
            ]},
        ]
    )
    assert [r["data"] for r in collect_image_refs(msgs)] == ["u1", "u2", "u3"]


def test_fetch_decodes_data_uri_and_raw_b64():
    refs = [
        {"kind": "url", "data": f"data:image/png;base64,{PNG}"},
        {"kind": "b64", "data": PNG},
    ]
    assert asyncio.run(fetch_image_bytes(refs, _config())) == [b"fakepng", b"fakepng"]


def test_fetch_failures_surface_as_generation_error(monkeypatch):
    from freetoken.server import generation as gen

    # bypass the capability gate; the fetch failure itself must become a GenerationError
    monkeypatch.setattr(gen, "image_reject_reason", lambda config: None)
    state = SimpleNamespace(config=_config())
    with pytest.raises(GenerationError):
        asyncio.run(gen._resolve_images([{"kind": "url", "data": "ftp://nope"}], state))


def test_image_gate_reasons():
    assert "text-model-only" in image_reject_reason(_config(text_model_only=True))
    assert "vision" in image_reject_reason(_config(model_path="/nonexistent"))


def test_stats_model_card_lists_the_accepted_input_modalities():
    assert derive_model_card(_config())["input_modalities"] == ["text"]
    assert derive_model_card(_config(vision_enabled=True))["input_modalities"] == ["text", "image"]


def test_media_domain_allowlist():
    from freetoken.mm.media import _check_media_domain

    config = _config(allowed_media_domains="cdn.example.com, Other.COM.")
    _check_media_domain("https://cdn.example.com/a.png", config)  # allowed: no raise
    _check_media_domain("https://OTHER.com./b.png", config)  # case/root-dot normalized
    with pytest.raises(ValueError, match="allowed domains"):
        _check_media_domain("https://evil.com/a.png", config)
    # empty allowlist admits any domain
    _check_media_domain("https://evil.com/a.png", _config())

    with pytest.raises(ValueError, match="allowed domains"):
        asyncio.run(
            fetch_image_bytes([{"kind": "url", "data": "https://evil.com/a.png"}], config)
        )


def test_local_media_requires_allowlisted_root(tmp_path):
    img = tmp_path / "img.png"
    img.write_bytes(b"fakepng")
    url = f"file://{img}"

    # gate off (default): rejected
    with pytest.raises(ValueError, match="allowed-local-media-path"):
        asyncio.run(fetch_image_bytes([{"kind": "url", "data": url}], _config()))

    # gate on, file under the root: served
    config = _config(allowed_local_media_path=str(tmp_path))
    assert asyncio.run(fetch_image_bytes([{"kind": "url", "data": url}], config)) == [b"fakepng"]

    # RFC 8089 local authority refers to the same file as file:///... .
    for authority in ("localhost", "LOCALHOST", "localhost."):
        local_url = f"file://{authority}{img}"
        assert asyncio.run(fetch_image_bytes([{"kind": "url", "data": local_url}], config)) == [b"fakepng"]

    # Non-local authorities must not be interpreted as filesystem paths.
    remote_url = f"file://remote.invalid{img}"
    with pytest.raises(ValueError, match="no host or use localhost"):
        asyncio.run(fetch_image_bytes([{"kind": "url", "data": remote_url}], config))

    # a path outside the root is rejected even with the gate on
    with pytest.raises(ValueError, match="subpath"):
        asyncio.run(fetch_image_bytes([{"kind": "url", "data": "file:///etc/hostname"}], config))


def test_image_token_budget_flags_land_in_the_multimodal_config():
    from unittest.mock import patch

    from freetoken.server.args import parse_args

    hf = SimpleNamespace(to_dict=lambda: {"architectures": ["Qwen3VLForConditionalGeneration"], "torch_dtype": "bfloat16"})
    with patch("freetoken.utils.cached_load_hf_config", lambda _path: hf):
        args, _ = parse_args([
            "--model", "/models/anon", "--image-min-tokens", "64", "--image-max-tokens", "1024",
            "--mm-processor-kwargs", '{"size": {"longest_edge": 4096}}',
        ])
        assert (args.mm.image_min_tokens, args.mm.image_max_tokens) == (64, 1024)
        assert args.mm.processor_kwargs == {"size": {"longest_edge": 4096}}
        assert parse_args(["--model", "/models/anon"])[0].mm.processor_kwargs == {}
        with pytest.raises(SystemExit):  # argparse reports the bad pair and exits
            parse_args(["--model", "/models/anon", "--image-min-tokens", "2048", "--image-max-tokens", "1024"])


@pytest.mark.parametrize("mode, parser", [("qwen4", "qwen4"), ("dsv4", "deepseekv32"), ("dsv41", "deepseekv32")])
def test_submit_generation_prepares_encoder_requests(monkeypatch, mode, parser):
    # The renderer's prepare_request must run before images are collected and before the parsers read the kwargs
    from freetoken.core import SamplingParams
    from freetoken.server import generation
    from freetoken.tokenizer.renderers import select_renderer_class

    async def resolve(refs, state):
        return [ref["data"].encode() for ref in refs]

    monkeypatch.setattr(generation, "_resolve_images", resolve)
    sent = []

    async def send_one(msg):
        sent.append(msg)

    def tool_result(call_id, image):
        return {"role": "tool", "tool_call_id": call_id, "content": [
            {"type": "image", "freetoken_ref": {"kind": "url", "data": image}}]}

    calls = [{"id": cid, "type": "function", "function": {"name": "shot", "arguments": {}}} for cid in ("a", "b")]
    # DSV4 folds a late system message into the tool results, which must not undo their order
    late_system = [{"role": "system", "content": "note"}] if mode == "dsv4" else []
    spec = generation.GenSpec(
        messages=[{"role": "user", "content": "two screenshots"}, {"role": "assistant", "content": "", "tool_calls": calls},
                  tool_result("b", "img-b"), *late_system, tool_result("a", "img-a")],
        sampling_params=SamplingParams(),
        chat_template_kwargs={"reasoning_effort": "off"},
    )
    state = SimpleNamespace(renderer_class=select_renderer_class(mode), new_user=lambda: 1, send_one=send_one,
                            config=SimpleNamespace(reasoning_parser=parser))
    asyncio.run(generation.submit_generation(spec, state))

    # The encoder renders tool results in call order, so the images must follow it
    assert sent[0].images == [b"img-a", b"img-b"]
    # The tokenizer worker prepares the request again and must get the same messages
    assert state.renderer_class.prepare_request(spec.messages, spec.chat_template_kwargs) == (spec.messages, spec.chat_template_kwargs)
    # Thinking is off in the prompt, so the answer is content, not reasoning
    assert generation._make_reasoning_parser(spec, state).parse_non_stream("5") == ("", "5")
