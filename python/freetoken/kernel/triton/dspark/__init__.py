"""Triton kernels of the DSpark speculative draft.

``mix_rmsnorm`` the per-layer mixes of the target's tapped features.
``norm_rope``   per-head RMSNorm + RoPE of the draft's q and k, in place.
``markov``      the Markov head step: GRU gate, softcapped step logits and their argmax.
"""

from .markov import markov_argmax, markov_gate, markov_logits
from .mix_rmsnorm import mix_rmsnorm
from .norm_rope import norm_rope_

__all__ = ["markov_argmax", "markov_gate", "markov_logits", "mix_rmsnorm", "norm_rope_"]
