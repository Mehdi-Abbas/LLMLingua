"""
utils.py
========

Small shared helpers: GPT-3.5-compatible token counting (the paper's unit of
measure), resumable JSONL I/O and timing.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Iterator, List


@lru_cache(maxsize=1)
def _encoder():
    """``cl100k_base`` is GPT-3.5-Turbo's tokenizer, which the paper uses to
    count tokens (Appendix A.2).  Returns ``None`` if tiktoken is missing."""
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def gpt35_tokens(text: str) -> int:
    """Number of GPT-3.5 tokens in ``text`` (whitespace split as last resort)."""
    enc = _encoder()
    if enc is None:
        return len(text.split())
    return len(enc.encode(text, disallowed_special=()))


def calibrate_budget(make_ctx, budget: float, target_gpt35: float, tol: float = 0.03, rounds: int = 3):
    """Rescale a small-LM token budget until the compressed context is within
    ``tol`` of ``target_gpt35`` GPT-3.5 tokens.

    The small LM's tokenizer is not GPT-3.5's, and compressed fragments
    re-tokenise differently from fluent text (the paper's "Limitations"
    mentions this).  ``make_ctx(budget) -> (ctx_text, extra)`` is called at
    most ``rounds`` times.  Returns ``(ctx, extra, history)``.
    """
    history = []
    for _ in range(rounds):
        ctx, extra = make_ctx(budget)
        got = gpt35_tokens(ctx)
        history.append({"budget_small_lm": round(budget, 1), "gpt35_tokens": got})
        if abs(got - target_gpt35) <= tol * target_gpt35:
            break
        budget *= target_gpt35 / max(1, got)
    return ctx, extra, history


def read_jsonl(path: os.PathLike) -> List[Dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line truncated by a crash/disconnect is simply recomputed
    return rows


def append_jsonl(path: os.PathLike, rows: Iterable[Dict]) -> None:
    """Append rows and flush immediately, so a Colab disconnect loses nothing."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_json(path: os.PathLike, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: os.PathLike):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def batched(items: List, n: int) -> Iterator[List]:
    for i in range(0, len(items), n):
        yield items[i : i + n]
