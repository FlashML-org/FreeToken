from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import torch
from freetoken.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from freetoken.core import Batch


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    min_p: torch.Tensor | None = None
    greedy_mask: torch.Tensor | None = None
    penalties: list[tuple[int, torch.Tensor, float, float]] = field(default_factory=list)
    logprobs_n: int = 0


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def sampling_module():
    """flashinfer.sampling when installed, else the triton kernels with the same API."""
    from freetoken.kernel.backend import is_flashinfer_installed

    if is_flashinfer_installed():
        import flashinfer.sampling as sampling
    else:
        import freetoken.kernel.triton.sampling as sampling
    return sampling


def _min_p_filter(probs: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    # drop tokens below min_p * row max, then renormalize (min_p is a relative floor,
    # unlike top_p's mass cutoff); rows with max 0 keep their original distribution
    thr = min_p.clamp(0.0, 1.0).unsqueeze(-1) * probs.amax(dim=-1, keepdim=True)
    probs = probs.masked_fill(probs < thr, 0.0)
    return probs.div(probs.sum(dim=-1, keepdim=True).clamp_min(1e-12))


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    min_p: torch.Tensor | None = None,
) -> torch.Tensor:
    sampling = sampling_module()
    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if min_p is not None:
        probs = _min_p_filter(probs, min_p)
    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


def token_logprobs(logits: torch.Tensor, tokens: torch.Tensor, n: int) -> torch.Tensor:
    """[rows, 1 + 2n] pack per row of raw (grammar-masked, pre-penalty) logits:
    log-softmax at ``tokens``, then top-n ids and their logprobs (vLLM default:
    unfiltered, temperature not applied). Greedy argmax rows land at ~0.0."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    cols = [logp.gather(1, tokens.long().unsqueeze(1))]
    if n:
        top = logp.topk(n, dim=-1)
        cols += [top.indices.to(torch.int32), top.values]
    return torch.cat(cols, dim=1)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def prepare(self, batch: Batch) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        is_greedy = [p.is_greedy for p in params]
        penalties = []
        for row, req in enumerate(batch.reqs):
            p = req.sampling_params
            if not (p.presence_penalty or p.frequency_penalty) or not req.can_decode:
                continue
            if req.output_token_counts is None:
                req.output_token_counts = torch.zeros(
                    self.vocab_size, dtype=torch.int32, device=self.device
                )
            penalties.append(
                (row, req.output_token_counts, p.presence_penalty, p.frequency_penalty)
            )
        if all(is_greedy):
            return BatchSamplingArgs(
                temperatures=None,
                penalties=penalties,
                logprobs_n=max((p.top_logprobs if p.logprobs else 0 for p in params), default=0),
            )

        MIN_P = MIN_T = 1e-6
        # Greedy outputs are selected explicitly in sample(); use neutral sampling
        # parameters for those rows instead of approximating argmax at low temperature.
        ts = [1.0 if g else max(p.temperature, MIN_T) for p, g in zip(params, is_greedy)]
        top_ks = [
            min(p.top_k, self.vocab_size) if not g and p.top_k >= 1 else self.vocab_size
            for p, g in zip(params, is_greedy)
        ]
        top_ps = [
            1.0 if g else min(max(p.top_p, MIN_P), 1.0)
            for p, g in zip(params, is_greedy)
        ]
        min_ps = [0.0 if g else min(max(p.min_p, 0.0), 1.0) for p, g in zip(params, is_greedy, strict=True)]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p = None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        min_p = (
            make_device_tensor(min_ps, torch.float32, self.device)
            if any(m > 0.0 for m in min_ps)
            else None
        )
        greedy_mask = (
            make_device_tensor(is_greedy, torch.bool, self.device) if any(is_greedy) else None
        )
        return BatchSamplingArgs(
            temperatures,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            greedy_mask=greedy_mask,
            penalties=penalties,
            logprobs_n=max((p.top_logprobs if p.logprobs else 0 for p in params), default=0),
        )

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        with torch.cuda.nvtx.range("Sampler"):
            if args.penalties:
                logits = logits.float().clone()
                for row, counts, presence, frequency in args.penalties:
                    logits[row] -= frequency * counts + presence * (counts > 0)
            if args.temperatures is None:  # greedy sampling
                tokens = torch.argmax(logits, dim=-1)
            else:
                tokens = sample_impl(
                    logits.float(), args.temperatures, args.top_k, args.top_p, args.min_p
                )
                if args.greedy_mask is not None:
                    # Mixed batches still run probability sampling for all rows, but
                    # greedy rows must follow argmax's deterministic tie-breaking.
                    greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
                    tokens = torch.where(args.greedy_mask, greedy_tokens, tokens)
            # Update on the sampling stream: overlapped scheduling can prepare the next
            # batch before the previous token reaches Req.input_ids on the CPU.
            for row, counts, _, _ in args.penalties:
                counts.scatter_add_(
                    0, tokens[row : row + 1].long(), counts.new_ones(1)
                )
            return tokens

    def sample_verify(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor:
        """One token per verify row as decode would sample it, ``drafts`` [bs, k] giving k+1 rows per request.

        Row j of a request is penalized as if its drafts d1..dj were already committed; the penalty counts are not updated.
        """
        bs, k = drafts.shape
        width = k + 1
        if args.penalties:
            logits = self._penalize_rows(logits, args, drafts)
        if args.temperatures is None:
            return torch.argmax(logits, dim=-1)

        def rows(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.repeat_interleave(width)

        tokens = sample_impl(
            logits.float(),
            rows(args.temperatures),
            rows(args.top_k),
            rows(args.top_p),
            rows(args.min_p),
        )
        if args.greedy_mask is not None:
            greedy_tokens = torch.argmax(logits, dim=-1).to(tokens.dtype)
            tokens = torch.where(rows(args.greedy_mask), greedy_tokens, tokens)
        return tokens

    def probs(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor | None:
        """[bs*(k+1), V] fp32 distribution each verify row samples from (softmax(T), then top-k, then top-p, as the fused samplers apply them), penalized like sample_verify and one-hot at the argmax on greedy rows; None when every request is greedy."""
        if args.temperatures is None:
            return None
        sampling = sampling_module()
        width = drafts.shape[1] + 1
        if args.penalties:
            logits = self._penalize_rows(logits, args, drafts)
        top = None if args.greedy_mask is None else torch.argmax(logits, dim=-1, keepdim=True)
        probs = sampling.softmax(logits.float(), args.temperatures.repeat_interleave(width), enable_pdl=is_sm90_supported())
        # frees the penalized copy before the renorms allocate theirs
        del logits
        if args.min_p is not None:
            probs = _min_p_filter(probs, args.min_p.repeat_interleave(width))
        if args.top_k is not None:
            probs = sampling.top_k_renorm_probs(probs, args.top_k.repeat_interleave(width))
        if args.top_p is not None:
            probs = sampling.top_p_renorm_probs(probs, args.top_p.repeat_interleave(width))
        if top is not None:
            greedy = args.greedy_mask.repeat_interleave(width).unsqueeze(1)
            hot = torch.where(greedy, 1.0, probs.gather(1, top))
            probs.masked_fill_(greedy, 0.0).scatter_(1, top, hot)
        return probs

    def _penalize_rows(self, logits: torch.Tensor, args: BatchSamplingArgs, drafts: torch.Tensor) -> torch.Tensor:
        k = drafts.shape[1]
        width = k + 1
        logits = logits.float().clone()
        # (row j, draft i) pairs with i < j: row j has seen drafts 0..j-1
        pair_rows, pair_drafts = torch.tril_indices(width, k, offset=-1, device=logits.device)
        earlier = torch.ones(k, k, dtype=torch.bool, device=logits.device).tril(-1)
        for req_row, counts, presence, frequency in args.penalties:
            block = logits[req_row * width : (req_row + 1) * width]
            block -= frequency * counts + presence * (counts > 0)
            if k == 0:
                continue
            d = drafts[req_row].long()
            # presence applies once per token: only to a draft that is new to both the counts and the earlier drafts
            first = ~((d.unsqueeze(1) == d.unsqueeze(0)) & earlier).any(dim=1)
            extra = frequency + presence * ((counts[d] == 0) & first).float()
            block.index_put_((pair_rows, d[pair_drafts]), -extra[pair_drafts], accumulate=True)
        return logits
