"""
gsm8k.py
========

Data loading, prompt construction and scoring for GSM8K (Cobbe et al., 2021).

Prompt (as in the paper, Appendix A.1)
--------------------------------------
The original prompt is the *complex* 8-shot chain-of-thought prompt of
Fu et al. (2023b), ``prompt_hardest.txt`` from the chain-of-thought-hub
(vendored in ``data/gsm8k_prompt_hardest.txt``).  It is 2,366 GPT-3.5
tokens long, the same "Full-shot 2,366 tokens" as in Table 2 of the paper.

Each test prompt has three components:

* instruction    ``"Follow the given examples and answer the question."``
                 (wording from the paper's Figure 1 and Figure 7)
* demonstrations the 8 CoT exemplars (blank-line separated)
* question       ``"Question: <q>\\nLet's think step by step"``, the same
                 format the exemplars use, so the model continues with a
                 CoT ending in ``"The answer is N"``.

Scoring is Exact Match on the final number, following chain-of-thought-hub.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = REPO_ROOT / "data" / "gsm8k_prompt_hardest.txt"

INSTRUCTION = "Follow the given examples and answer the question."
QUESTION_TEMPLATE = "Question: {question}\nLet's think step by step"


def load_demonstrations(path: Path = PROMPT_PATH) -> List[str]:
    """Return the 8 chain-of-thought demonstrations of the complex prompt."""
    text = path.read_text(encoding="utf-8").strip()
    return [d.strip() for d in text.split("\n\n") if d.strip()]


def format_question(question: str) -> str:
    return QUESTION_TEMPLATE.format(question=question.strip())


def load_gsm8k(split: str = "test", limit: Optional[int] = None, seed: int = 0) -> List[Dict]:
    """Load GSM8K from the Hugging Face hub (``openai/gsm8k``, config ``main``).

    Returns dicts ``{"idx", "question", "answer" (full rationale), "gold" (number)}``.
    ``limit`` takes a fixed random subset (seeded) for quick experiments.
    """
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    rows = [
        {"idx": i, "question": r["question"], "answer": r["answer"], "gold": gold_answer(r["answer"])}
        for i, r in enumerate(ds)
    ]
    if limit is not None and limit < len(rows):
        import random

        rng = random.Random(seed)
        rows = sorted(rng.sample(rows, limit), key=lambda r: r["idx"])
    return rows


def gold_answer(answer_field: str) -> str:
    """GSM8K reference answers end with ``#### <number>``."""
    return _normalize_number(answer_field.split("####")[-1])


_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"


def _normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    s = s.rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return s
    return str(int(v)) if v == int(v) else str(v)


def extract_answer(generation: str) -> Optional[str]:
    """Pull the predicted final number out of a CoT generation.

    Priority:
    1. text after the last "answer is" (the exemplars' format),
    2. the last ``\\boxed{...}`` (common for modern instruct models),
    3. the last number in the generation (chain-of-thought-hub fallback).

    Anything after a hallucinated follow-up ``"Question:"`` is ignored.
    """
    text = generation.split("\nQuestion:")[0]
    m = list(re.finditer(r"answer is[:\s]*\**\s*(" + _NUM + ")", text, re.I))
    if m:
        return _normalize_number(m[-1].group(1))
    m = list(re.finditer(r"\\boxed\{([^}]*)\}", text))
    if m:
        nums = re.findall(_NUM, m[-1].group(1))
        if nums:
            return _normalize_number(nums[-1])
    nums = re.findall(_NUM, text)
    return _normalize_number(nums[-1]) if nums else None


def is_correct(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold
