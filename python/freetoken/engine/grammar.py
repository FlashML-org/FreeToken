"""xgrammar runtime for grammar-guided decoding.

The scheduler holds one ``GrammarRuntime`` per engine; each constrained request
keeps its own ``GrammarMatcher`` on the ``Req``. Masks are filled on the CPU in
``_prepare_batch`` (before the forward) and applied to the logits right before
sampling, so ordinary decode, prefill and speculative verify share one path:
verify rows get masks for every draft prefix, only committed tokens advance
the persistent matcher. A missing xgrammar install or a non-tekken tokenizer
leaves the runtime disabled and generation unconstrained.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from freetoken.core import Batch, Req

logger = logging.getLogger(__name__)

# compiled grammars keyed by the rendered Lark string; a request's grammar is
# usually shared across many requests, so compile once per engine
_CACHE_MAX = 32


class GrammarRuntime:
    """Tokenizer-bound xgrammar state: TokenizerInfo, compiled-grammar cache."""

    def __init__(self, tokenizer: Any) -> None:
        self._compiled: dict[str, Any] = {}
        self._tokenizer_info: Any = None
        self._vocab_size: int | None = None
        try:
            from xgrammar import TokenizerInfo, VocabType

            inner = tokenizer.tokenizer.instruct_tokenizer.tokenizer
            vocab = inner.vocab()
            self._tokenizer_info = TokenizerInfo(
                [piece.encode("utf-8") for piece in vocab],
                VocabType.RAW,
                vocab_size=len(vocab),
                stop_token_ids=[tokenizer.eos_token_id],
            )
            self._vocab_size = len(vocab)
        except Exception:
            logger.debug("grammar runtime unavailable (no xgrammar or non-tekken tokenizer)", exc_info=True)

    @property
    def enabled(self) -> bool:
        return self._tokenizer_info is not None

    def matcher_for(self, req: Req) -> Any | None:
        """The request's persistent matcher, created on first use."""
        if not self.enabled or not req.grammar or req.grammar_disabled:
            return None
        if req.grammar_matcher is None:
            try:
                import xgrammar as xg

                if req.grammar not in self._compiled:
                    if len(self._compiled) >= _CACHE_MAX:
                        self._compiled.pop(next(iter(self._compiled)))
                    self._compiled[req.grammar] = xg.GrammarCompiler(self._tokenizer_info).compile_lark(req.grammar)
                req.grammar_matcher = xg.GrammarMatcher(self._compiled[req.grammar])
            except Exception:
                # an uncompilable grammar (bad user schema) must degrade to
                # unconstrained generation, never crash the scheduler loop
                logger.debug("grammar compile failed; request unconstrained", exc_info=True)
                req.grammar_disabled = True
                return None
        return req.grammar_matcher

    def fill_batch_masks(self, batch: Batch, drafts_by_req: Sequence[torch.Tensor | None]) -> torch.Tensor | None:
        """[rows, words] int32 bitmask for the batch's sampling rows, or None.

        ``drafts_by_req`` parallels ``batch.reqs``: None on prefill/decode, else
        the request's k draft ids in order. Verify row j is masked by a fork
        advanced through drafts 0..j-1; the persistent matcher is untouched.
        """
        import xgrammar as xg

        rows: list[torch.Tensor | None] = []
        for req, drafts in zip(batch.reqs, drafts_by_req, strict=True):
            try:
                rows.append(self._fill_req_masks(xg, req, drafts))
            except Exception:
                # a matcher failure must not crash the scheduler loop; the
                # request falls back to unconstrained generation
                logger.debug("grammar mask fill failed; request unconstrained", exc_info=True)
                req.grammar_disabled = True
                rows.append(None)
        if all(r is None for r in rows):
            return None
        assert self._vocab_size is not None  # enabled implies TokenizerInfo built
        width = batch.rows_per_req or 1
        # bitmask bit 1 = allowed, so an unconstrained row is all-ones, not
        # all-zeros (which would ban every token)
        out = torch.full((len(rows) * width, self._vocab_size // 32), -1, dtype=torch.int32)
        rem = self._vocab_size % 32
        if rem:
            out[:, -1] &= (1 << rem) - 1
        for i, r in enumerate(rows):
            if r is not None:
                out[i * width : i * width + r.shape[0]] = r
        return out

    def _fill_req_masks(self, xg: Any, req: Req, drafts: torch.Tensor | None) -> torch.Tensor | None:
        """Bitmask rows for one request (None = unconstrained)."""
        matcher = self.matcher_for(req)
        if matcher is None:
            return None
        assert self._vocab_size is not None  # enabled implies TokenizerInfo built
        if drafts is None:
            bm = xg.allocate_token_bitmask(1, self._vocab_size)
            matcher.fill_next_token_bitmask(bm)
            return bm
        bm = xg.allocate_token_bitmask(len(drafts) + 1, self._vocab_size)
        matcher.fill_next_token_bitmask(bm[0].unsqueeze(0))
        prev = matcher
        for j, draft in enumerate(drafts.tolist()):
            cur = prev.fork()
            if not cur.accept_token(int(draft)):
                # a draft the grammar rejects: keep the rows already computed
                # and leave the rest unconstrained; rejection still verifies
                bm[j + 1 :] = -1
                rem = self._vocab_size % 32
                if rem:
                    bm[j + 1 :, -1] &= (1 << rem) - 1
                break
            cur.fill_next_token_bitmask(bm[j + 1].unsqueeze(0))
            prev = cur
        return bm

    def accept(self, req: Req, token: int) -> None:
        """Advance the request's matcher past one committed token; a token the
        grammar rejects disables the grammar for the rest of the request."""
        matcher = req.grammar_matcher
        if matcher is None or req.grammar_disabled:
            return
        try:
            if not matcher.accept_token(token):
                req.grammar_disabled = True
        except Exception:
            logger.debug("grammar matcher rejected a committed token", exc_info=True)
            req.grammar_disabled = True


def apply_grammar_masks(logits: torch.Tensor, masks: torch.Tensor, *, vocab_size: int) -> None:
    """Mask the first ``masks.shape[0]`` rows of ``logits`` in place."""
    import xgrammar as xg

    xg.apply_token_bitmask_inplace(
        logits[: masks.shape[0]], masks.to(logits.device, non_blocking=True),
        vocab_size=vocab_size, backend="auto",
    )


def build_grammar(
    tokenizer: Any,
    *,
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    response_format: dict[str, Any] | None = None,
    parallel_tool_calls: bool = True,
) -> str | None:
    """Render the Lark grammar for a chat request on a tekken tokenizer.

    Returns None for unconstrained requests, non-tekken tokenizers and any
    rendering failure (grammar is a constraint, never a hard requirement).
    """
    try:
        from freetoken.models.mistral_large5.grammar import build_mistral_grammar

        inner = tokenizer.tokenizer.instruct_tokenizer.tokenizer
        version_num = inner.version.version_num
        return build_mistral_grammar(
            special_token_id=inner.get_special_token,
            version_num=version_num,
            supports_model_settings=inner.version.supports_model_settings,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            parallel_tool_calls=parallel_tool_calls,
        )
    except Exception:
        # Silent here would look like grammar working while the model
        # free-generates malformed calls; surface it without failing.
        logger.warning("grammar build skipped; generating unconstrained", exc_info=True)
        return None


__all__ = ["GrammarRuntime", "build_grammar"]
