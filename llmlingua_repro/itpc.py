"""
itpc.py
=======

Implementation of **Section 4.2 / Algorithm 2: Iterative Token-level Prompt
Compression (ITPC)**.

Why iterate?  If every token's surprisal is computed once on the
*original* prompt (as Selective-Context does), the estimate assumes that all
preceding tokens are still present.  After compression they are not, and a
token that looked predictable ("redundant") may become essential once its
context has been dropped.  The paper calls this the conditional
independence assumption (Eq. 4).

ITPC splits the prompt into segments ``s_1 ... s_m`` (``segment_size``=100
tokens in the paper) and processes them left to right:

    for each segment s_j:
        p(s_j)  <- surprisal of s_j's tokens given the *compressed* prefix  (Eq. 5)
        gamma_j <- threshold such that a fraction tau_{s_j} of s_j survives (Eq. 6)
        s~_j    <- {tokens of s_j with surprisal > gamma_j}                  (Eq. 7)
        prefix  <- prefix + s~_j          (extend the KV cache)

Computing gamma_j as a quantile and then keeping tokens above it is the same
as keeping the ``round(tau * |s_j|)`` most surprising tokens, which is what
we do (ties broken by position, the result is deterministic).

The non-iterative variant needed for ablation i ("w/o Iterative Token-level
Prompt Compression") uses the very same loop, except that the *original*
segment, not the compressed one, is appended to the prefix.  Every token is
then scored against an uncompressed history, exactly as in a single forward
pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .small_lm import PrefixState


@dataclass
class TokenTrace:
    """Per-token diagnostic record (used for the analysis figures)."""

    component: str
    token_id: int
    loss: Optional[float]  # None when the segment was kept/dropped wholesale
    kept: bool


def compress_component(
    state: PrefixState,
    ids: List[int],
    rate: float,
    segment_size: int = 100,
    iterative: bool = True,
    component: str = "",
    trace: Optional[List[TokenTrace]] = None,
) -> List[int]:
    """Compress one prompt component (instruction / demonstrations / question).

    Parameters
    ----------
    state:
        Prefix state holding the already-compressed prompt.  It is advanced
        in place.
    ids:
        Small-LM token ids of this component.
    rate:
        Target compression rate tau_{s_j} for every segment of the component
        (Eq. 6).  1.0 keeps everything, 0.0 drops everything.
    segment_size:
        Segment length in tokens (paper: 100).
    iterative:
        ``True`` = ITPC (condition on the compressed prefix).
        ``False`` = ablation, condition on the original prefix.

    Returns
    -------
    The kept token ids, in their original order.
    """
    rate = float(min(1.0, max(0.0, rate)))
    kept_all: List[int] = []
    seen = 0        # tokens of this component processed so far
    kept_count = 0  # tokens of this component kept so far

    for start in range(0, len(ids), segment_size):
        seg = ids[start : start + segment_size]
        seen += len(seg)
        # Budget carried over across segments so that rounding errors do
        # not accumulate: after j segments we should have kept round(rate * seen).
        n_keep = int(round(rate * seen)) - kept_count
        n_keep = max(0, min(len(seg), n_keep))

        losses: Optional[List[float]] = None
        if n_keep == len(seg):
            kept = list(seg)  # nothing to drop: no need to run the model
            keep_mask = [True] * len(seg)
        elif n_keep == 0:
            kept, keep_mask = [], [False] * len(seg)
        else:
            losses = state.score(seg)  # Eq. 5: p(s_j | s~_<j)
            # Eq. 6/7: the n_keep highest-surprisal tokens = tokens above gamma_j.
            top = sorted(range(len(seg)), key=lambda i: (-losses[i], i))[:n_keep]
            keep_set = set(top)
            keep_mask = [i in keep_set for i in range(len(seg))]
            kept = [t for t, m in zip(seg, keep_mask) if m]

        # Advance the prefix: compressed segment for ITPC, original for the ablation.
        state.append(kept if iterative else seg)
        kept_all.extend(kept)
        kept_count += len(kept)

        if trace is not None:
            for i, (tok, m) in enumerate(zip(seg, keep_mask)):
                trace.append(TokenTrace(component, tok, None if losses is None else losses[i], m))
    return kept_all
