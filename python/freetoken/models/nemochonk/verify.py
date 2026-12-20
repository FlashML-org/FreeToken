"""Fixed four-row verification sections between variable-length attention calls."""

from __future__ import annotations

import torch


def sections(blocks):
    """Each section starts at a sparse mixer or the beginning of the model."""
    starts = [i for i, block in enumerate(blocks) if not i or block.sparse]
    return tuple(blocks[a:b] for a, b in zip(starts, starts[1:] + [len(blocks)]))


def _state_tensors(history, keys):
    for p in keys:
        conv, state = history[p]
        yield conv["q"]
        yield conv["k"]
        yield conv["v"]
        yield state


class VerifySection:
    """Own the graph buffers. Never capture a request's transient history views."""

    def __init__(self, model, blocks, streams, attention, pool):
        self.keys = tuple(f"layers.{b.mixer}.attention." for b in blocks if not b.sparse)
        # commit_prefix selects a different slice after each acceptance decision.
        # Snapshot the *inputs* before gdp replaces history entries with its outputs.
        self.streams = torch.empty_like(streams, memory_format=torch.contiguous_format)
        self.attention = torch.empty_like(attention) if attention is not None else None
        self.state_inputs = [torch.empty_like(t, memory_format=torch.contiguous_format)
                             for t in _state_tensors(model._history, self.keys)]
        buffers = iter(self.state_inputs)
        initial = {}
        for p in self.keys:
            conv = {k: next(buffers) for k in ("q", "k", "v")}
            initial[p] = conv, next(buffers)
        # The engine owns a single non-default stream. The caller has already
        # run an eager verification with these shapes to warm the kernels.
        live = model._history
        self.graph = torch.cuda.CUDAGraph()
        model._history = initial
        try:
            self.graph.capture_begin(pool=pool)
            try:
                self.output = model._section(blocks, self.streams, self.attention, verify=True)
            finally:
                self.graph.capture_end()
            self.history = model._history
        finally:
            model._history = live

    def stage_history(self, history):
        # A later section's outputs can occupy an earlier section's temporary
        # storage in the shared pool. Save all accepted rows before replay 0.
        if self.keys:
            torch._foreach_copy_(self.state_inputs, list(_state_tensors(history, self.keys)))

    def replay(self, streams, attention, history):
        self.streams.copy_(streams)
        if attention is not None:
            self.attention.copy_(attention)
        self.graph.replay()
        history.update(self.history)
        return self.output
