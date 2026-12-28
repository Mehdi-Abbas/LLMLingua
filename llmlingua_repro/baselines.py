"""
baselines.py
============

Baseline prompt-compression methods from Table 2 / Figure 3 of the paper,
re-implemented on the **same small LM** as LLMLingua for a fair comparison
(the paper also uses its own small LM for Selective-Context).

Every function compresses only the *context* (instruction + demonstrations)
to a token budget measured with the small LM's tokenizer.  The question is
appended untouched by the caller, which favours the baselines slightly; this
is the same convention as the paper's token counts (Table 2 counts exclude
the question).

Methods
-------
* :func:`k_shot`                - keep the first ``n`` demonstrations ("1-shot").
* :func:`random_tokens`         - drop random tokens (sanity floor).
* :func:`sentence_selection`    - keep the highest-perplexity sentences
                                  ("Sentence Selection" / "Random Selection").
* :func:`selective_context`     - Li (2023): drop low self-information
                                  lexical units (phrases, words or sentences).
* :func:`remove_stopwords`      - NLTK stop-word removal (Table 3 ablation vi).
* :data:`LLM_GENERATION_INSTRUCTIONS` - Appendix C prompts for the
                                  "GPT4-Generation" baseline; here the
                                  *target* LLM performs the rewrite
                                  (``scripts/llm_generation_baseline.py``).
"""

from __future__ import annotations

import bisect
import random
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .small_lm import SmallLM
from .stopwords import NLTK_ENGLISH_STOPWORDS


# ---------------------------------------------------------------------- #
# Generic helpers: text "units" covering a string, each with leading space
# ---------------------------------------------------------------------- #
@dataclass
class Unit:
    start: int   # char offset (inclusive), includes the leading whitespace
    end: int     # char offset (exclusive)
    score: float = 0.0
    n_tokens: int = 0


def _units_from_core_spans(text: str, cores: List[tuple[int, int]]) -> List[Unit]:
    """Turn non-overlapping *core* spans into units that tile the whole text.

    The whitespace before a core span belongs to that unit, so concatenating
    any subset of units in order reproduces the original spacing.
    """
    cores = sorted(cores)
    units, prev_end = [], 0
    for s, e in cores:
        if s < prev_end:  # overlapping core (should not happen) - skip
            continue
        units.append(Unit(prev_end, e))
        prev_end = e
    if units and prev_end < len(text):
        units[-1].end = len(text)  # trailing whitespace
    return units


def _assign_tokens(lm: SmallLM, text: str, units: List[Unit], losses: Optional[List[float]] = None):
    """Attach small-LM token counts (and summed surprisal) to every unit."""
    enc = lm.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [u.start for u in units]
    for i, (s, e) in enumerate(enc["offset_mapping"]):
        anchor = max(s, e - 1)  # last char of the token decides its unit
        j = max(0, bisect.bisect_right(starts, anchor) - 1)
        units[j].n_tokens += 1
        if losses is not None:
            units[j].score += losses[i]
    return enc["input_ids"]


def _greedy_keep(units: List[Unit], budget: float, order: List[int]) -> List[bool]:
    """Keep units in ``order`` while they fit in ``budget`` tokens (skip-and-continue)."""
    keep = [False] * len(units)
    used = 0
    for i in order:
        if used + units[i].n_tokens <= budget:
            keep[i] = True
            used += units[i].n_tokens
    return keep


def _render(text: str, units: List[Unit], keep: List[bool]) -> str:
    return "".join(text[u.start : u.end] for u, k in zip(units, keep) if k).strip()


def _join_context(instruction: str, body: str, sep: str = "\n\n") -> str:
    return sep.join(p for p in (instruction, body) if p.strip())


# ---------------------------------------------------------------------- #
# Baselines
# ---------------------------------------------------------------------- #
def k_shot(instruction: str, demonstrations: Sequence[str], n: int = 1, sep: str = "\n\n") -> str:
    """Keep only the first ``n`` demonstrations (paper's "1-shot" row)."""
    return _join_context(instruction, sep.join(demonstrations[:n]), sep)


def random_tokens(lm: SmallLM, instruction: str, demonstrations: Sequence[str], budget: float,
                  seed: int = 0, sep: str = "\n\n") -> str:
    """Drop uniformly random demonstration tokens until ``budget`` is met."""
    ids = lm.encode(sep.join(demonstrations))
    n_keep = max(0, int(budget) - lm.count_tokens(instruction))
    keep = sorted(random.Random(seed).sample(range(len(ids)), min(n_keep, len(ids))))
    return _join_context(instruction, lm.decode([ids[i] for i in keep]), sep)


_SENT_RE = re.compile(r"[^\n]+?(?:[.!?](?=\s)|$)", re.M)


def _sentence_spans(text: str) -> List[tuple[int, int]]:
    """Sentence-ish spans: CoT lines, further split at sentence punctuation."""
    spans = []
    for m in _SENT_RE.finditer(text):
        s, e = m.start(), m.end()
        while s < e and text[s].isspace():
            s += 1
        if s < e:
            spans.append((s, e))
    return spans


def sentence_selection(lm: SmallLM, instruction: str, demonstrations: Sequence[str], budget: float,
                       order: str = "ppl", seed: int = 0, sep: str = "\n\n") -> str:
    """Keep whole sentences, most perplexing first ("Sentence Selection").

    ``order="random"`` gives the paper's "Random Selection" baseline.
    Each sentence's perplexity is computed on its own, i.e. without context.
    """
    text = sep.join(demonstrations)
    units = _units_from_core_spans(text, _sentence_spans(text))
    _assign_tokens(lm, text, units)
    if order == "ppl":
        for u in units:
            u.score = lm.sequence_ppl(text[u.start : u.end].strip())
        ranking = sorted(range(len(units)), key=lambda i: -units[i].score)
    else:
        ranking = list(range(len(units)))
        random.Random(seed).shuffle(ranking)
    keep = _greedy_keep(units, budget - lm.count_tokens(instruction), ranking)
    return _join_context(instruction, _render(text, units, keep), sep)


_NLP = None


def _spacy():
    """Load spaCy's small English model once (None if unavailable)."""
    global _NLP
    if _NLP is None:
        try:
            import spacy

            _NLP = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        except Exception:  # spaCy or the model is not installed
            _NLP = False
    return _NLP or None


def selective_context(lm: SmallLM, instruction: str, demonstrations: Sequence[str], budget: float,
                      unit: str = "phrase", sep: str = "\n\n") -> tuple[str, str]:
    """Selective-Context (Li, 2023), budget-constrained version.

    1. One forward pass of the small LM gives the self-information
       ``-log p(x_i | x_<i)`` of every token, conditioned on the *original*
       context (no iteration, the key difference from ITPC).
    2. Tokens are merged into lexical units, and a unit's self-information
       is the sum over its tokens (self-information is additive):
         * ``"phrase"``   - spaCy noun chunks + remaining words (the paper's setting),
         * ``"word"``     - whitespace words (fallback when spaCy is absent),
         * ``"sentence"`` - sentences.
    3. Units are kept from most to least informative until the token budget
       is used up.  Li (2023) filters by a percentile instead; with a fixed
       token budget the two are equivalent.

    Returns ``(compressed_context, unit_type_actually_used)``.
    """
    text = sep.join(demonstrations)
    if unit == "phrase" and _spacy() is None:
        unit = "word"  # graceful fallback, recorded in the experiment metadata
    if unit == "phrase":
        doc = _spacy()(text)
        cores, covered = [], set()
        for nc in doc.noun_chunks:
            cores.append((nc.start_char, nc.end_char))
            covered.update(range(nc.start, nc.end))
        for tok in doc:
            if tok.i not in covered and not tok.is_space:
                cores.append((tok.idx, tok.idx + len(tok.text)))
    elif unit == "word":
        cores = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    elif unit == "sentence":
        cores = _sentence_spans(text)
    else:
        raise ValueError(unit)

    units = _units_from_core_spans(text, cores)
    ids = lm.encode(text)
    losses = lm.token_losses(ids)
    _assign_tokens(lm, text, units, losses)
    ranking = sorted(range(len(units)), key=lambda i: -units[i].score)
    keep = _greedy_keep(units, budget - lm.count_tokens(instruction), ranking)
    return _join_context(instruction, _render(text, units, keep), sep), unit


_STOP_RE = re.compile(
    r"(?<![\w'])(?:" + "|".join(re.escape(w) for w in sorted(NLTK_ENGLISH_STOPWORDS, key=len, reverse=True)) + r")(?![\w'])",
    re.IGNORECASE,
)


def remove_stopwords(text: str) -> str:
    """Delete NLTK English stop words, keeping punctuation and line breaks."""
    out = _STOP_RE.sub("", text)
    out = re.sub(r"[ \t]{2,}", " ", out)          # collapse runs of spaces
    out = re.sub(r" +([,.?!;:])", r"\1", out)       # no space before punctuation
    return "\n".join(line.strip() for line in out.split("\n"))


# Appendix C of the paper: the ten instructions used for "GPT4-Generation".
# ``{pct}`` and ``{tokens}`` are filled with the target budget so that the
# instructions match each compression constraint.
LLM_GENERATION_INSTRUCTIONS = [
    "Could you please rephrase the paragraph to make it short, and keep {pct}% tokens?",
    "Condense the passage to retain only {pct}% of its original tokens, while preserving its meaning.",
    "Short the sentences to {tokens} tokens.",
    "Trim the text down to {tokens} tokens in total.",
    "Please provide a concise summary of the given examples in several sentences, ensuring that all reasoning information is included.",
    "Summarize the provided examples in a few sentences, maintaining all essential reasoning aspects.",
    "Remove redundancy and express the text concisely in English, ensuring that all key information and reasoning processes are preserved.",
    "Eliminate repetitive elements and present the text concisely, ensuring that key details and logical processes are retained.",
    "Follow these steps to shorten the given text content: 1. First, calculate the amount of information contained in each sentence, and remove sentences with less information. 2. Next, further condense the text by removing stop words, unnecessary punctuation, and redundant expressions. Refine the content while ensuring that all key information is retained. Let's do it step by step.",
    "To shorten the given text, follow these steps: a) Determine the information value of each sentence and remove those with lower value. b) Further reduce the text by removing stop words, unneeded punctuation, and superfluous expressions, while making sure to keep all vital information intact. Let's do it step by step.",
]
