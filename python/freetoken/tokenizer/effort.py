"""Reasoning-effort dialect handling.

Each checkpoint's template/encoder accepts only its own effort vocabulary and
hard-fails on the rest, while clients speak whatever dialect their provider
taught them. Named levels project onto the numeric scale vLLM and SGLang share,
and out-of-vocabulary values quantize to the nearest supported gear instead of
failing the request. The vocabulary is probed from the checkpoint's own
template, never from a static table: a parser-family registry cannot be keyed
correctly (Qwen3 and Qwen3.8 resolve to the same parser but only the latter
grades effort).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

#: Values must match vLLM's and SGLang's inkling table so the ecosystems agree
#: on what "medium" means relative to "xhigh".
EFFORT_SCALE: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}

KNOWN_REASONING_EFFORTS = tuple(EFFORT_SCALE)


#: OpenAI's effort triple -- the common-denominator vocabulary every dialect
#: understands.
OPENAI_EFFORT_TRIPLE = ("low", "medium", "high")

#: The graded ladder served to a template that grades effort WITHOUT validating
#: it (muse-glimmer's "Reasoning strength"). Such a template interpolates any
#: string, so its probed ``supported`` set is the whole scale -- but the
#: checkpoint's trained levels are the ladder names, and never-advertised
#: dialects (minimal / none / max) must quantize onto them instead of reaching
#: the model verbatim.
GRADED_EFFORT_LADDER = ("low", "medium", "high", "xhigh")


def effective_efforts(profile: EffortProfile) -> frozenset[str]:
    """The vocabulary a checkpoint is actually served (and advertised) with.

    A NARROWED ``supported`` set is authoritative -- narrowing only ever comes
    from observed rejections. A grader that accepted the whole scale validated
    nothing, so pass-through would interpolate off-vocabulary values
    ("minimal", "max") into the prompt verbatim: it is capped to its dialect's
    ladder instead -- the strength dialect's documented levels top out at xhigh
    (muse-glimmer's model card), a plain effort grader keeps the OpenAI triple
    (the only vocabulary such a template is known to understand)."""
    if not profile.consumes_effort:
        return frozenset()
    if profile.validates or profile.supported != frozenset(KNOWN_REASONING_EFFORTS):
        return profile.supported
    ladder = GRADED_EFFORT_LADDER if profile.strength_dialect else OPENAI_EFFORT_TRIPLE
    vocab = {name for name in ladder if name in profile.supported}
    if profile.default:
        vocab.add(profile.default)
    return frozenset(vocab)

#: Protocol-level thinking toggles, broadcast in every spelling the ecosystem's
#: templates read (``enable_thinking`` bool: qwen/glm/gemma/dsv4;
#: ``thinking_mode`` string: minimax-m3). Jinja ignores undeclared variables,
#: so a template simply picks the knob it knows -- no per-family routing needed.
THINKING_OFF_KWARGS = {"enable_thinking": False, "thinking_mode": "disabled"}
THINKING_ON_KWARGS = {"enable_thinking": True, "thinking_mode": "enabled"}
THINKING_ADAPTIVE_KWARGS = {"thinking_mode": "adaptive"}


def resolve_thinking_mode(chat_template_kwargs: dict[str, Any] | None, tools: Any | None) -> str:
    """Resolve the thinking mode (``"thinking"`` or ``"chat"``) for a chat request.

    The parse side's default (``server/generation.py``) for reasoning parsers
    without a rule of their own, on chat-template rendering; encoder renderers
    settle ``enable_thinking`` in ``prepare_request`` instead. Thinking is on
    when tools are offered or when the caller requests it via
    ``chat_template_kwargs``.
    """
    ctk = chat_template_kwargs or {}
    mode = str(ctk.get("thinking_mode") or "chat")
    if tools or ctk.get("enable_thinking") or ctk.get("thinking"):
        mode = "thinking"
    if mode not in ("chat", "thinking"):
        mode = "chat"
    return mode


@dataclass(frozen=True)
class EffortProfile:
    """What one checkpoint's template/encoder accepts, learned by probing it.

    ``default`` is the supported name whose rendering is byte-identical to
    passing no effort at all. ``consumes_effort`` False means no probe round
    ever changed its output or raised -- the template ignores the knob, so
    requests should not carry it. ``validates`` True means the probe saw a known
    name rejected, or a made-up name rejected by a template that reads the effort:
    only then is ``supported`` a real vocabulary rather than "this
    template interpolates anything". ``strength_dialect`` True means the
    template reads the ``reasoning_strength`` spelling (muse-glimmer's family,
    whose documented ladder tops out at xhigh) rather than only
    ``reasoning_effort``. ``integer_range`` records a validated 1-100 budget
    accepted independently of the named effort vocabulary.
    """

    supported: frozenset[str]
    default: str | None
    consumes_effort: bool
    validates: bool = False
    strength_dialect: bool = False
    integer_range: tuple[int, int] | None = None


@dataclass(frozen=True)
class ThinkingProfile:
    """A checkpoint's thinking controls, learned by probing its template.

    ``toggleable``: the off/on broadcasts render differently. ``has_adaptive``:
    thinking_mode "adaptive" is a third distinct state (minimax-m3).
    ``default_state``: which state the bare render matches ("on" when not
    toggleable or unmatched).
    """

    efforts: EffortProfile
    toggleable: bool
    has_adaptive: bool
    default_state: str  # "on" | "off" | "adaptive"


#: A gear farther than this on the scale misrepresents the request; drop the
#: value and let the template default apply. Keeps "medium" from escalating to
#: a gear 0.2 away, while "high" still reaches Qwen's "xhigh" (0.09 away).
_MAX_QUANTIZE_DISTANCE = 0.15


def quantize_effort(value: Any, profile: EffortProfile) -> str | int | None:
    """Map a client's effort onto ``profile``; ``None`` means "send nothing".

    In-vocabulary values pass through untouched. Other named levels land on the
    nearest supported gear within ``_MAX_QUANTIZE_DISTANCE`` -- except "max",
    which is reachable only by its own name (vLLM's DSV4 rule: an extreme
    opt-in gear must never be entered by rounding). Everything else drops to
    the template default. With "max" excluded the remaining scale values are
    unique, so quantization is deterministic across processes.
    """
    if profile.integer_range is not None and isinstance(value, (int, float)):
        low, high = profile.integer_range
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"reasoning_effort must be an integer in [{low}, {high}]")
        return value
    supported = effective_efforts(profile)
    if not supported:
        return None
    if isinstance(value, str) and value in supported:
        return value
    position = EFFORT_SCALE.get(value) if isinstance(value, str) else None
    if position is None:
        return None
    if profile.validates:
        # The template hard-fails on anything outside its vocabulary (the
        # probe observed rejections), so silently dropping the request to
        # the template default would misrepresent it -- e.g. medium falling
        # back to high on a low/high/max template. Reject explicitly.
        raise ValueError(
            f"reasoning_effort {value!r} is not supported by this checkpoint "
            f"(supported: {', '.join(sorted(supported))})"
        )
    ranked = sorted(
        (name for name in supported if name != "max"),
        key=lambda name: (abs(EFFORT_SCALE[name] - position), -EFFORT_SCALE[name]),
    )
    if ranked and abs(EFFORT_SCALE[ranked[0]] - position) <= _MAX_QUANTIZE_DISTANCE:
        return ranked[0]
    return None


def budget_to_effort(budget: int, profile: EffortProfile) -> str | None:
    """Map an Anthropic thinking ``budget_tokens`` onto the profile's gear.

    Budget is a token cap, not a strength dial, so the mapping is a coarse
    log ladder onto EFFORT_SCALE positions, then the nearest supported gear.
    Always lands on a supported gear (never raises like ``quantize_effort``
    on a validating profile), or None when the profile takes no effort.
    """
    supported = effective_efforts(profile)
    if not supported:
        return None
    if budget <= 1024:
        target = 0.2
    elif budget <= 4096:
        target = 0.7
    elif budget <= 16384:
        target = 0.9
    else:
        target = 0.99
    return min(
        supported,
        key=lambda name: (abs(EFFORT_SCALE[name] - target), -EFFORT_SCALE[name]),
    )


#: One tool flips tool-conditional paths (a template may grade effort only
#: when tools are offered).
_PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "noop",
            "description": "No-op probe tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]

_UNKNOWN_EFFORT = "__freetoken_unknown_effort__"

#: (extra chat_template_kwargs, tools) per probe round: templates read effort
#: unconditionally, under tool-forced thinking, or only under an explicit
#: thinking opt-in -- one round per shape.
_PROBE_ROUNDS: tuple[tuple[dict[str, Any], list[dict[str, Any]] | None], ...] = (
    ({}, None),
    ({}, _PROBE_TOOLS),
    ({"enable_thinking": True}, None),
)


def probe_effort_profile(
    render: Callable[[dict[str, Any], list[dict[str, Any]] | None], Any],
) -> EffortProfile:
    """Learn a checkpoint's effort vocabulary by rendering probes through it.

    ``render(chat_template_kwargs, tools)`` returns a comparable rendering and
    raises on rejection. A round whose no-effort baseline raises is skipped:
    the template rejected the probe conversation shape, not the effort.
    """
    rejected: set[str] = set()
    diverged: set[str] = set()
    matches_baseline: dict[str, bool] = {name: True for name in KNOWN_REASONING_EFFORTS}
    ran_rounds = 0
    integer_range = None
    # a template that rejects a name off every scale checks its vocabulary, even when it
    # accepts every known name (Inkling 2 grades all seven)
    rejects_unknown = False

    for base_kwargs, tools in _PROBE_ROUNDS:
        try:
            baseline = render(dict(base_kwargs), tools)
        except Exception:  # noqa: BLE001 -- template rejects the probe shape, not the effort
            continue
        ran_rounds += 1
        try:
            render({**base_kwargs, "reasoning_effort": _UNKNOWN_EFFORT}, tools)
        except Exception:  # noqa: BLE001 -- any raise means "not accepted"
            rejects_unknown = True
        # A round where no gear diverges and none is rejected never reads
        # effort (e.g. DSV4 without tools): its acceptances are vacuous and
        # must not widen the vocabulary, nor its rejections narrow it.
        round_rejected: set[str] = set()
        round_reads = False
        for name in KNOWN_REASONING_EFFORTS:
            try:
                rendering = render({**base_kwargs, "reasoning_effort": name}, tools)
            except Exception:  # noqa: BLE001 -- any raise means "not accepted"
                round_rejected.add(name)
                matches_baseline[name] = False
                continue
            if _renderings_differ(rendering, baseline):
                round_reads = True
                diverged.add(name)
                matches_baseline[name] = False
        if round_rejected or round_reads:
            rejected |= round_rejected
        # Only a validated budget range is a numeric capability; arbitrary Jinja
        # interpolation must not advertise support for numeric reasoning effort.
        if _accepts_integer_budget(render, base_kwargs, tools):
            integer_range = (1, 100)

    if ran_rounds == 0:
        # Nothing learnable: sending no effort is the only safe rendering.
        return EffortProfile(supported=frozenset(), default=None, consumes_effort=False)

    # Which spelling does the template read? A render that moves on the
    # reasoning_strength kwarg alone marks the muse dialect (its ladder differs).
    strength_dialect = False
    try:
        baseline = render({}, None)
        moved = render({"reasoning_strength": "low"}, None)
        strength_dialect = _renderings_differ(moved, baseline)
    except Exception:  # noqa: BLE001 -- a rejecting template is not this dialect
        strength_dialect = False

    supported = frozenset(name for name in KNOWN_REASONING_EFFORTS if name not in rejected)
    consumes = bool(rejected or diverged or integer_range)
    default = None
    if consumes:
        defaults = [name for name in supported if matches_baseline[name]]
        if defaults:
            default = max(defaults, key=lambda name: EFFORT_SCALE[name])
    return EffortProfile(
        supported=supported,
        default=default,
        consumes_effort=consumes,
        validates=bool(rejected) or (consumes and rejects_unknown),
        strength_dialect=strength_dialect,
        integer_range=integer_range,
    )


def _accepts_integer_budget(render, base_kwargs, tools) -> bool:
    for value in (0, 101):
        try:
            render({**base_kwargs, "reasoning_effort": value}, tools)
        except Exception:  # noqa: BLE001 -- the encoder owns validation
            continue
        return False
    outputs = []
    for value in range(1, 101):
        try:
            outputs.append(render({**base_kwargs, "reasoning_effort": value}, tools))
        except Exception:  # noqa: BLE001
            return False
    return _renderings_differ(outputs[0], outputs[-1])


def probe_thinking_profile(
    render: Callable[[dict[str, Any], list[dict[str, Any]] | None], Any],
    efforts: EffortProfile,
) -> ThinkingProfile:
    """Learn a checkpoint's thinking-toggle behavior by rendering the broadcast
    kwargs through its template. Same contract as ``probe_effort_profile``; a
    template that rejects any toggle probe is treated as not toggleable."""
    try:
        baseline = render({}, None)
        off = render(dict(THINKING_OFF_KWARGS), None)
        on = render(dict(THINKING_ON_KWARGS), None)
    except Exception:  # noqa: BLE001 -- can't observe the toggle; assume none
        return ThinkingProfile(efforts=efforts, toggleable=False, has_adaptive=False, default_state="on")
    toggleable = _renderings_differ(off, on)
    has_adaptive = False
    adaptive = None
    if toggleable:
        try:
            adaptive = render(dict(THINKING_ADAPTIVE_KWARGS), None)
            has_adaptive = _renderings_differ(adaptive, off) and _renderings_differ(adaptive, on)
        except Exception:  # noqa: BLE001 -- adaptive is not a state this template knows
            has_adaptive = False
    default_state = "on"
    if toggleable:
        if not _renderings_differ(baseline, off):
            default_state = "off"
        elif has_adaptive and not _renderings_differ(baseline, adaptive):
            default_state = "adaptive"
    return ThinkingProfile(
        efforts=efforts,
        toggleable=toggleable,
        has_adaptive=has_adaptive,
        default_state=default_state,
    )


def thinking_off_kwargs(chat_template_kwargs: dict[str, Any], profile: ThinkingProfile) -> dict[str, Any]:
    """A thinking-off request (``enable_thinking`` False, no effort) on a template without a
    thinking toggle renders its "none" effort gear when it has one (Inkling 2: level 0.0)."""
    if chat_template_kwargs.get("enable_thinking") is not False or chat_template_kwargs.get("reasoning_effort") is not None:
        return chat_template_kwargs
    if profile.toggleable or "none" not in effective_efforts(profile.efforts):
        return chat_template_kwargs
    return {**chat_template_kwargs, "reasoning_effort": "none"}


def _renderings_differ(a: Any, b: Any) -> bool:
    try:
        return bool(a != b)
    except Exception:  # noqa: BLE001 -- exotic tensor comparison; treat as divergence
        return True
