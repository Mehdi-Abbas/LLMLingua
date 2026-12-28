"""
budget_controller.py
====================

Implementation of **Section 4.1 / Algorithm 1 (Budget Controller)** of

    Jiang et al., "LLMLingua: Compressing Prompts for Accelerated Inference of
    Large Language Models", EMNLP 2023.

The budget controller is the *coarse-grained* half of LLMLingua.  Given a
prompt ``x = (x_ins, x_dems, x_que)`` and an overall target compression rate
``tau`` it

1. derives the compression rate available for the demonstrations (Eq. 2)::

       tau_dems = (tau * L - (tau_ins * L_ins + tau_que * L_que)) / L_dems

2. ranks all demonstrations by their perplexity under the small LM
   (descending: "surprising" demonstrations carry the most information) and
   keeps whole demonstrations until adding another would exceed
   ``k * tau_dems * L_dems`` tokens (``k`` = granular control coefficient);

3. hands the unused part of that coarse budget to the instruction and the
   question (Eq. 3)::

       delta_tau = (k * tau_dems * L_dems - L~_D) / (L_ins + L_que)

The output is consumed by the fine-grained token-level stage (``itpc.py``).

Design decisions where the paper is under-specified (all documented in
``docs/REPORT.md``):

* **At least one demonstration is always kept.**  At 20x the coarse budget
  ``k * tau_dems * L_dems`` (~235 tokens) is smaller than every GSM8K
  demonstration, so a literal reading of Algorithm 1 would keep none.  The
  paper's own 20x example (Fig. 1 / Fig. 4) contains exactly one compressed
  demonstration, and the official code also always keeps the first ranked
  one, so we do the same.
* **delta_tau is clipped at 0.**  When the forced demonstration overshoots
  the coarse budget, Eq. 3 would become negative and would *shrink* the
  question's budget, contradicting the paper's principle that questions
  need the lowest compression.
* Selected demonstrations are re-emitted in their **original order**
  (official implementation default, ``reorder_context="original"``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .small_lm import SmallLM


@dataclass
class BudgetDecision:
    """Everything the token-level stage needs from the budget controller."""

    selected: List[int]            # indices of kept demonstrations (original order)
    ranking: List[int]             # all demonstration indices, best first
    demo_ppl: List[float]          # perplexity of each demonstration
    tau_dems: float                # Eq. 2
    coarse_budget: float           # k * tau_dems * L_dems
    selected_tokens: int           # L~_D
    delta_tau: float               # Eq. 3 (clipped to >= 0)


def demo_compression_rate(
    target_tokens: float, l_ins: int, l_dems: int, l_que: int, tau_ins: float, tau_que: float
) -> float:
    """Eq. 2: compression rate left for the demonstrations.

    ``target_tokens`` is ``tau * L`` (the overall token budget).  Clipped to
    [0, 1] because a budget larger than the demonstrations means "no
    demonstration-level compression needed".
    """
    if l_dems <= 0:
        return 1.0
    tau_dems = (target_tokens - (tau_ins * l_ins + tau_que * l_que)) / l_dems
    return float(min(1.0, max(0.0, tau_dems)))


def rank_demonstrations(
    lm: SmallLM,
    demonstrations: Sequence[str],
    method: str = "ppl",
    seed: int = 0,
    cached_ppl: Optional[List[float]] = None,
    question: str = "",
) -> tuple[list[int], list[float]]:
    """Algorithm 1, lines 3-4: order demonstrations for selection.

    ``method="ppl"``      - descending perplexity (the paper's method).
    ``method="random"``   - random order; this is ablation iv,
                            "Ours w/ Random Selection in Budget Controller".
    ``method="question"`` - **our extension** (not in the LLMLingua paper,
                            in the spirit of its successor LongLLMLingua):
                            rank by how well a demonstration/context block
                            predicts the question, i.e. ascending mean
                            surprisal of the question tokens conditioned on
                            the block.  Used in the log experiment, where
                            plain perplexity cannot tell relevant from
                            irrelevant random IDs.
    """
    idx = list(range(len(demonstrations)))
    if method == "question":
        if not question:
            raise ValueError("question-aware ranking needs the question")
        q_ids = lm.encode(question)
        scores = []
        for d in demonstrations:
            st = lm.new_prefix()
            st.append(lm.encode(d))
            l = st.score(q_ids)
            scores.append(sum(l) / max(1, len(l)))
        idx.sort(key=lambda i: scores[i])
        return idx, scores
    ppl = cached_ppl if cached_ppl is not None else [lm.sequence_ppl(d) for d in demonstrations]
    if method == "ppl":
        idx.sort(key=lambda i: -ppl[i])
    elif method == "random":
        random.Random(seed).shuffle(idx)
    else:
        raise ValueError(f"unknown ranking method {method!r}")
    return idx, ppl


def select_demonstrations(
    ranking: Sequence[int], demo_lengths: Sequence[int], coarse_budget: float, min_keep: int = 1
) -> List[int]:
    """Algorithm 1, lines 5-11: greedy demonstration-level selection.

    Walks the ranking and keeps a demonstration while the running total stays
    within ``coarse_budget`` tokens; the first demonstration that does not
    fit stops the loop ("Break").  ``min_keep`` demonstrations are always
    kept (see module docstring).
    """
    chosen: List[int] = []
    total = 0
    for i in ranking:
        if total + demo_lengths[i] > coarse_budget and len(chosen) >= min_keep:
            break
        chosen.append(i)
        total += demo_lengths[i]
    return sorted(chosen)  # original order


def run_budget_controller(
    lm: SmallLM,
    demonstrations: Sequence[str],
    target_tokens: float,
    l_ins: int,
    l_que: int,
    tau_ins: float = 0.85,
    tau_que: float = 0.9,
    k: float = 2.0,
    ranking_method: str = "ppl",
    seed: int = 0,
    cached_ppl: Optional[List[float]] = None,
    separator_tokens: int = 0,
    question: str = "",
) -> BudgetDecision:
    """Full Algorithm 1.

    Parameters
    ----------
    target_tokens:
        Overall budget ``tau * L`` for the *whole* prompt.
    l_ins, l_que:
        Token lengths of the instruction and question.
    separator_tokens:
        Tokens of the separator placed between two demonstrations; counted
        so that ``L~_D`` matches the text actually fed to the token stage.
    """
    demo_lengths = [lm.count_tokens(d) + separator_tokens for d in demonstrations]
    l_dems = sum(demo_lengths)

    tau_dems = demo_compression_rate(target_tokens, l_ins, l_dems, l_que, tau_ins, tau_que)
    coarse_budget = k * tau_dems * l_dems

    ranking, ppl = rank_demonstrations(lm, demonstrations, ranking_method, seed, cached_ppl, question)
    selected = select_demonstrations(ranking, demo_lengths, coarse_budget)
    selected_tokens = sum(demo_lengths[i] for i in selected)

    # Eq. 3 - hand the unused coarse budget to instruction + question.
    denom = l_ins + l_que
    delta_tau = (coarse_budget - selected_tokens) / denom if denom > 0 else 0.0
    delta_tau = max(0.0, delta_tau)

    return BudgetDecision(
        selected=selected,
        ranking=ranking,
        demo_ppl=ppl,
        tau_dems=tau_dems,
        coarse_budget=coarse_budget,
        selected_tokens=selected_tokens,
        delta_tau=delta_tau,
    )
