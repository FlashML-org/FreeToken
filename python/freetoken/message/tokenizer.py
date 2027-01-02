from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from freetoken.core import SamplingParams

from .utils import deserialize_type, serialize_type


@dataclass
class BaseTokenizerMsg:
    @staticmethod
    def encoder(msg: BaseTokenizerMsg) -> Dict:
        return serialize_type(msg)

    @staticmethod
    def decoder(json: Dict) -> BaseTokenizerMsg:
        return deserialize_type(globals(), json)


@dataclass
class BatchTokenizerMsg(BaseTokenizerMsg):
    data: List[BaseTokenizerMsg]


@dataclass
class DetokenizeMsg(BaseTokenizerMsg):
    uid: int
    # tokens committed this step, in order: one per decode step, up to k+1 per speculative verify
    next_tokens: List[int]
    finished: bool
    finish_reason: str | None = None
    # The stop string that ended generation (if any), so the detokenizer can trim it
    # and everything after it from the final output.
    matched_stop: str | None = None
    # The request's stop strings (None when it has none), so the detokenizer can hold back
    # a trailing partial-stop prefix instead of streaming it and then needing to retract.
    stop_strs: list[str] | None = None
    # KV page-pool usage snapshot at this step (not-evictable used/total), passed
    # through to the frontend for the shell status bar. 0/0 for owned-KV models.
    kv_used_pages: int = 0
    kv_total_pages: int = 0
    # GDN (mamba) state-pool slot usage (used/total) for hybrid models, else 0/0.
    mamba_used_slots: int = 0
    mamba_total_slots: int = 0
    # Window (swa) pool token usage (used/total) for SWA models, else 0/0.
    swa_used_tokens: int = 0
    swa_total_tokens: int = 0
    # Bytes this engine process holds on the GPU (torch reserved pool). 0 on CPU.
    gpu_mem_bytes: int = 0
    # Expert slot-cache counters, cumulative since the cache last reset its stats, stamped on
    # the finished reply only (one device read per request). 0/0/0 when stats are off.
    moe_calls: int = 0
    moe_active: int = 0
    moe_missing: int = 0
    # NVMe expert tier counters, cumulative like the three above; 0 without the tier.
    moe_disk_rows: int = 0
    moe_staged_rows: int = 0
    moe_disk_bytes: int = 0
    moe_promotions: int = 0
    # experts copied ahead by --moe-prefetch router, cumulative; 0 when off
    moe_prefetched: int = 0
    # Scheduler-measured per-request timings (ReqStats.finish): on the terminal reply,
    # plus every intermediate reply when sampling_params.timings_per_token was set;
    # None on other intermediate replies, errors and aborts.
    timings: dict | None = None


@dataclass
class PromptAdmittedMsg(BaseTokenizerMsg):
    """Scheduler -> tokenizer accounting signal for an admitted prompt.

    Emitted exactly once, after the request's first prefill batch has been prepared
    successfully. ``prompt_tokens`` is the complete prompt length, even when the
    prefill itself is chunked. ``cached_tokens`` is the prefix-cache hit — the subset
    of ``prompt_tokens`` served from cache instead of recomputed.
    """

    uid: int
    prompt_tokens: int
    cached_tokens: int = 0


@dataclass
class TokenizeMsg(BaseTokenizerMsg):
    uid: int
    text: str | List[Dict[str, Any]]
    sampling_params: SamplingParams
    chat_template_kwargs: Dict[str, Any] | None = None
    tools: List[Dict[str, Any]] | None = None
    images: List[bytes] | None = None
    inline_system_policy: str | None = None


@dataclass
class AbortMsg(BaseTokenizerMsg):
    uid: int


@dataclass
class CacheRebuildMsg(BaseTokenizerMsg):
    # api server -> tokenizer worker (pure passthrough to CacheRebuildBackendMsg).
    request_id: str
    moe_cache_size: int | None = None
    num_pages: int | None = None
    num_mamba_slots: int | None = None
    num_swa_pages: int | None = None
    mode: str = "if_idle"


@dataclass
class CacheRebuildResultMsg(BaseTokenizerMsg):
    # scheduler -> detokenizer worker (passthrough to CacheRebuildReply).
    request_id: str
    status: str  # "ok" | "busy" | "failed"
    moe_cache_size: int = 0
    num_pages: int = 0
    mamba_slots: int = 0
    num_swa_pages: int = 0
    error: str | None = None


@dataclass
class FlushCacheMsg(BaseTokenizerMsg):
    # api server -> tokenizer worker (pure passthrough to FlushCacheBackendMsg).
    request_id: str
    timeout: float = 0.0


@dataclass
class FlushCacheResultMsg(BaseTokenizerMsg):
    # scheduler -> detokenizer worker (passthrough to FlushCacheReply).
    request_id: str
    status: str  # "ok" | "busy" | "timeout" | "unsupported"
    error: str | None = None


@dataclass
class ErrorReplyMsg(BaseTokenizerMsg):
    # scheduler -> tokenizer/detokenizer worker -> frontend: a request the scheduler cannot
    # serve (e.g. its prompt exceeds the KV budget). The worker translates it into a terminal
    # UserReply(error=...) so the client gets a prompt error instead of hanging on a `finished`
    # reply that will never come. Mirrors the CacheRebuildResultMsg passthrough pattern.
    uid: int
    error: str
    # Stable machine-readable reason, mirrored onto the wire as OpenAI's error `code` so a client
    # can react without parsing prose. Today only "context_length_exceeded" (prompt longer than
    # the servable context); None = no specific class, the message is all there is.
    code: str | None = None
