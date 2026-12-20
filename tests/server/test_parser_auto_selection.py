"""`--tool-call-parser auto` / `--reasoning-parser auto`: architecture -> parser name.

Three tables are maintained independently -- the model registry, the substring cascade in
``server/args.py``, and the two parser factories -- and nothing links them. Add a model family and
forget the cascade, and the model serves perfectly: it just stops emitting tool calls and stops
separating out its thinking, because it silently fell through to the generic default. Every other
parser test still passes, since they all start from a parser name that is already correct.

So this drives the *live* registry rather than a list: a newly registered architecture is covered
the moment it is added, and has to be dispositioned here to stay green.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from freetoken.models.register import _MODEL_REGISTRY
from freetoken.server.args import parse_args
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.reasoning_parser import ReasoningParser

ARCHITECTURES = sorted(_MODEL_REGISTRY)

# The cascade also reads the model path, so the path here is deliberately anonymous: it must
# resolve off the checkpoint's own architecture, not off a directory somebody happened to name.
ANON_PATH = "/models/anon"

# Families with no thinking format of their own. Everything else must resolve to a real reasoning
# parser, and a new architecture landing here is the bug this file exists to catch.
NO_REASONING_FORMAT = {
    "LlamaForCausalLM",
    "LlamaGGUFForCausalLM",
    "MistralForCausalLM",
    "Mistral3ForConditionalGeneration",
    "Qwen2ForCausalLM",
    "Qwen2GGUFForCausalLM",
}

# `llama3` is the end of the cascade -- the answer when nothing matched.
GENERIC_TOOL_CALL_FALLBACK = "llama3"
NO_DEDICATED_TOOL_FORMAT = {"LlamaForCausalLM", "LlamaGGUFForCausalLM"}


class _Config:
    def __init__(self, data: dict) -> None:
        self._data = data

    def to_dict(self) -> dict:
        return self._data

    def __getattr__(self, name: str):
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(name) from None


def _inferred(architecture: str, path: str = ANON_PATH, model_type: str | None = None) -> tuple[str, str | None]:
    """(tool_call_parser, reasoning_parser) that `auto` picks for this architecture."""
    config = _Config({"architectures": [architecture], "torch_dtype": "bfloat16", **({"model_type": model_type} if model_type else {})})
    with patch("freetoken.utils.cached_load_hf_config", lambda _path: config):
        args, _run_shell = parse_args(["--model", path])
    return args.tool_call_parser, args.reasoning_parser


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_inferred_parser_names_are_names_the_factories_know(architecture):
    """A name the cascade invents but no factory can build fails at request time, not at boot."""
    tool_call, reasoning = _inferred(architecture)

    assert tool_call in FunctionCallParser.ToolCallParserEnum, tool_call
    if reasoning is not None:
        assert reasoning in ReasoningParser.ReasoningParserEnum, reasoning


def test_only_the_families_without_a_thinking_format_get_no_reasoning_parser():
    fell_through = {a for a in ARCHITECTURES if _inferred(a)[1] is None}
    assert fell_through == NO_REASONING_FORMAT


def test_only_the_families_without_a_tool_format_get_the_generic_fallback():
    fell_through = {
        a for a in ARCHITECTURES if _inferred(a)[0] == GENERIC_TOOL_CALL_FALLBACK
    }
    assert fell_through == NO_DEDICATED_TOOL_FORMAT


def test_qwen3_5_is_not_shadowed_by_the_generic_qwen_branch():
    """The cascade matches substrings in order, so the specific arm has to come first: a bare
    ``"qwen" -> qwen25`` reached earlier would swallow every later Qwen and lose its tool format."""
    assert _inferred("Qwen3_5MoeForConditionalGeneration")[0] == "qwen3_coder"
    assert _inferred("Qwen3_5ForConditionalGeneration")[0] == "qwen3_coder"
    assert _inferred("Qwen3MoeForCausalLM")[0] == "qwen25"


def test_qwen4_takes_the_qwen4_parsers():
    assert _inferred("Qwen4MoeForConditionalGeneration") == ("qwen4", "qwen4")
    # a Qwen4 GGUF shares the qwen4exp model_type with Qwen3.8-Flash-Next, which keeps the Qwen3 layout
    assert _inferred("Qwen4MoeGGUFForCausalLM", model_type="qwen4exp") == ("qwen4", "qwen4")
    assert _inferred("Qwen4ExpGGUFForCausalLM", model_type="qwen4exp") == ("qwen3_coder", "qwen3")


def test_deepseek_v41_is_not_shadowed_by_the_v4_branch():
    """V4.1's DSML leads every tag name with a space; the V4 arm (``"v4"`` is a substring of
    ``"v41"``) would hand it a tool parser that never sees a call."""
    assert _inferred("DeepseekV41ForCausalLM") == ("deepseekv41", "deepseekv32")
    assert _inferred("DeepseekV4ForCausalLM")[0] == "deepseekv32"


def test_an_explicit_choice_beats_inference():
    config = _Config({"architectures": ["DeepseekV4ForCausalLM"], "torch_dtype": "bfloat16"})
    with patch("freetoken.utils.cached_load_hf_config", lambda _path: config):
        off, _ = parse_args(["--model", ANON_PATH, "--reasoning-parser", "off"])
        pinned, _ = parse_args(["--model", ANON_PATH, "--reasoning-parser", "qwen3"])
    assert off.reasoning_parser is None
    assert pinned.reasoning_parser == "qwen3"


def test_an_explicit_tokenizer_mode_must_fit_the_checkpoint():
    # another family's encoder would render prompts the checkpoint and its parsers do not speak
    config = _Config({"architectures": ["DeepseekV41ForCausalLM"], "torch_dtype": "bfloat16"})
    with patch("freetoken.utils.cached_load_hf_config", lambda _path: config), \
            patch("freetoken.tokenizer.renderers.cached_load_hf_config", lambda _path: config):
        assert parse_args(["--model", ANON_PATH, "--tokenizer-mode", "dsv41"])[0].tokenizer_mode == "dsv41"
        assert parse_args(["--model", ANON_PATH, "--tokenizer-mode", "hf"])[0].tokenizer_mode == "hf"
        with pytest.raises(SystemExit):
            parse_args(["--model", ANON_PATH, "--tokenizer-mode", "dsv4"])


def test_flint_uses_optional_reasoning_and_xml_tool_calls():
    assert _inferred("FlintForCausalLM") == ("glm47", "flint")
    assert _inferred("FlintGGUFForCausalLM") == ("glm47", "flint")


def test_a_ricursive_directory_does_not_pick_the_ripple_parsers():
    """Ripple's HF org is ricursiveAI, so the name also lands in paths of checkpoints that are not Ripple."""
    for path in ("/models/ricursiveAI/anon", "/models/ricursive/anon"):
        assert _inferred("Glm4MoeForCausalLM", path) == _inferred("Glm4MoeForCausalLM")
