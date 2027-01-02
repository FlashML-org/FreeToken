"""Routing trace recorder for training a routing forecaster (``FREETOKEN_TRACE_DIR``).

Start the server with ``FREETOKEN_TRACE_DIR=<dir>`` and create ``<dir>/ENABLE``
to record routing. Capture the expert IDs before offload replaces them with
cache slot IDs. Each layer appends one record per call to these files.

    prefill_ids_Lxx.bin      int16 [n, top_k]    routed expert ids
    prefill_w_Lxx.bin        fp16  [n, top_k]    their weights
    prefill_h_Lxx.bin        fp16  [n, hidden]   the router input (layers per FREETOKEN_TRACE_HIDDEN)
    prefill_logits_Lxx.bin   fp16  [n, experts]  the router logits the layer computed
                                                 (FREETOKEN_TRACE_LOGITS=1; models whose MoE
                                                 layers are handed router logits)

and the first MoE layer also appends ``prefill_len.bin`` (int32 token count per call) and
``prefill_tok.bin`` (int32 token ids). ``FREETOKEN_TRACE_HIDDEN`` is ``1`` (every layer, the
default), ``0`` (none) or a comma list of layer ids such as ``9,19,29,39``. Decode calls are
recorded the same way into ``decode_*`` files only with ``FREETOKEN_TRACE_DECODE=1``, in eager
decode only (``--cuda-graph-max-bs 0``): capturing a decode graph with it set raises. Only the
primary tensor-parallel rank writes.

The files are flat and append-only; ``benchmarks/expert_forecaster`` reads them. Creating or
removing the ENABLE file turns recording on and off at the next call without a restart. Either
switch closes the cached file handles, and so does finding them unlinked, so after the directory
is deleted and made again the next write creates the files there afresh.
"""

from __future__ import annotations

import os

import torch

from freetoken.distributed import try_get_tp_info


def _hidden_layers(spec: str) -> frozenset[int] | None:
    """``FREETOKEN_TRACE_HIDDEN``: None for every layer (``1``), else the layer ids to write."""
    spec = spec.strip()
    if spec == "1":
        return None
    if spec == "0":
        return frozenset()
    try:
        return frozenset(int(x) for x in spec.split(",") if x.strip())
    except ValueError:
        # parsed while freetoken.layers.moe imports, so say which variable is wrong
        raise ValueError(
            f"FREETOKEN_TRACE_HIDDEN={spec!r}: use 1 (every layer), 0 (none) or a comma list of layer ids"
        ) from None


class RoutingTraceRecorder:
    def __init__(self, root: str) -> None:
        self.root = root
        self.hidden_layers = _hidden_layers(os.getenv("FREETOKEN_TRACE_HIDDEN", "1"))
        self.logits = os.getenv("FREETOKEN_TRACE_LOGITS", "0") == "1"
        self.decode = os.getenv("FREETOKEN_TRACE_DECODE", "0") == "1"
        self.files: dict[str, object] = {}
        self.on = {"prefill": False, "decode": False}
        self.enabled = False  # ENABLE at the last first-layer check, of either mode

    def _fh(self, name: str):
        fh = self.files.get(name)
        if fh is None:
            fh = open(os.path.join(self.root, name), "ab")
            self.files[name] = fh
        return fh

    def _close(self) -> None:
        for fh in self.files.values():
            fh.close()
        self.files.clear()

    def _check_enable(self, mode: str) -> None:
        on = os.path.exists(os.path.join(self.root, "ENABLE"))
        len_fh = self.files.get(f"{mode}_len.bin")
        if on != self.enabled or (len_fh is not None and os.fstat(len_fh.fileno()).st_nlink == 0):
            # a handle cached across a deleted directory keeps writing to unlinked files
            self._close()
        self.enabled = self.on[mode] = on

    def record(self, mode: str, layer: int, num_layers: int, input_ids: torch.Tensor | None,
               hidden_states: torch.Tensor, topk_weights: torch.Tensor, topk_ids: torch.Tensor,
               router_logits: torch.Tensor | None = None) -> None:
        if mode == "decode" and not self.decode:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            # host copies and file writes cannot be captured, and a replay would record nothing
            raise RuntimeError(
                "routing traces are recorded on the host and cannot run inside a CUDA graph capture; "
                "FREETOKEN_TRACE_DECODE=1 needs --cuda-graph-max-bs 0"
            )
        if layer == 0:
            self._check_enable(mode)
            if self.on[mode]:
                n = hidden_states.shape[0]
                self._fh(f"{mode}_len.bin").write(torch.tensor([n], dtype=torch.int32).numpy().tobytes())
                if input_ids is not None:
                    self._fh(f"{mode}_tok.bin").write(input_ids.reshape(-1)[:n].to(torch.int32).cpu().numpy().tobytes())
        if not self.on[mode]:
            return
        self._fh(f"{mode}_ids_L{layer:02d}.bin").write(topk_ids.to(torch.int16).cpu().numpy().tobytes())
        self._fh(f"{mode}_w_L{layer:02d}.bin").write(topk_weights.to(torch.float16).cpu().numpy().tobytes())
        if self.hidden_layers is None or layer in self.hidden_layers:
            self._fh(f"{mode}_h_L{layer:02d}.bin").write(hidden_states.to(torch.float16).cpu().numpy().tobytes())
        if self.logits and router_logits is not None:
            self._fh(f"{mode}_logits_L{layer:02d}.bin").write(router_logits.to(torch.float16).cpu().numpy().tobytes())
        if layer == num_layers - 1:
            for fh in self.files.values():
                fh.flush()


_RECORDER: RoutingTraceRecorder | None = (
    RoutingTraceRecorder(os.environ["FREETOKEN_TRACE_DIR"]) if os.getenv("FREETOKEN_TRACE_DIR") else None
)


def recorder() -> RoutingTraceRecorder | None:
    """The recorder on the primary tensor-parallel rank, else None: every rank routes the same
    tokens, and a single writer keeps each call once in the files."""
    if _RECORDER is None:
        return None
    tp = try_get_tp_info()
    return _RECORDER if tp is None or tp.is_primary() else None
