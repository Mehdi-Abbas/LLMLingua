"""
experiments.py
==============

Registry of every experimental *setting* in the reproduction, and the code
that turns a setting into the actual prompts sent to the target LLM.

A setting = (compression method, target compression ratio, small LM,
hyper-parameters).  Settings are grouped so the Colab notebook can run them
in priority order:

* ``reference`` - full-shot, 1-shot, zero-shot                (Table 2 rows)
* ``main``      - LLMLingua at 5x / 14x / 20x                  (Table 2 "Ours")
* ``baseline``  - Selective-Context, Sentence Selection, Random Selection
* ``ablation``  - Table 3 variants at the 1-shot (5x) constraint
* ``small_lm``  - other small LMs (Table 5, distribution alignment)
* ``curve``     - extra ratios for the Figure 3 curve (10x, 25x, 30x)
* ``llm_gen``   - the target LLM rewrites the prompt ("GPT4-Generation")

The target ratio ``R`` is defined like the paper: on the context
(instruction + demonstrations), measured in GPT-3.5 tokens, question
excluded.  Internally the budget is converted to small-LM tokens
(``L_ctx_small / R``).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import baselines as B
from .compressor import LLMLingua, LLMLinguaConfig
from .gsm8k import INSTRUCTION, format_question
from .small_lm import SmallLM
from .utils import calibrate_budget, gpt35_tokens

SEP = "\n\n"

# Small LMs.  The default mirrors the official LLMLingua repo
# (NousResearch/Llama-2-7b-chat-hf, an instruction-tuned 7B like the paper's Alpaca-7B).
SMALL_LMS: Dict[str, str] = {
    "llama2-7b-chat": "NousResearch/Llama-2-7b-chat-hf",   # default, "aligned"
    "llama2-7b": "NousResearch/Llama-2-7b-hf",             # w/o distribution alignment
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",  # same family as the target LLM
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",                   # its non-aligned base model
    "gpt2": "gpt2",                                        # GPT2-small, no alignment
    "gpt2-alpaca": "results/models/gpt2-alpaca",           # GPT2-small aligned by scripts/train_alignment.py
}
DEFAULT_SMALL_LM = "llama2-7b-chat"


@dataclass
class Setting:
    name: str
    group: str
    method: str
    ratio: Optional[float] = None
    small_lm: Optional[str] = None   # None = method needs no small LM
    params: dict = field(default_factory=dict)


def _ours(r, lm=DEFAULT_SMALL_LM, group="main", suffix="", **cfg) -> Setting:
    tag = "" if lm == DEFAULT_SMALL_LM else f"__{lm}"
    return Setting(f"llmlingua{suffix}_{r:g}x{tag}", group, "llmlingua", r, lm, cfg)


def all_settings() -> List[Setting]:
    S: List[Setting] = [
        Setting("full_shot", "reference", "full"),
        Setting("one_shot", "reference", "k_shot", params={"n": 1}),
        Setting("zero_shot", "reference", "zero_shot"),
    ]
    main_ratios = (5, 14, 20)  # paper: 1-shot / half-shot / quarter-shot constraints
    S += [_ours(r, trace=True) for r in main_ratios]
    for r in main_ratios:
        S.append(Setting(f"selective_context_{r}x", "baseline", "selective_context", r, DEFAULT_SMALL_LM, {"unit": "phrase"}))
        S.append(Setting(f"sentence_selection_{r}x", "baseline", "sentence", r, DEFAULT_SMALL_LM, {"order": "ppl"}))
        S.append(Setting(f"random_selection_{r}x", "baseline", "sentence", r, DEFAULT_SMALL_LM, {"order": "random"}))
    # Table 3 ablations, 1-shot (5x) constraint
    S += [
        _ours(5, group="ablation", suffix="_no_itpc", iterative=False),
        _ours(5, group="ablation", suffix="_no_budget_ctrl", use_budget_controller=False),
        _ours(5, group="ablation", suffix="_no_dynamic_ratio", dynamic_ratio=False),
        _ours(5, group="ablation", suffix="_random_bc", ranking="random"),
        _ours(5, "llama2-7b", group="ablation", suffix="_no_alignment"),
        Setting("remove_stopwords", "ablation", "stopwords"),
    ]
    # Critical-analysis variant: never compress the question (official-code behaviour)
    S += [_ours(r, group="ablation", suffix="_keep_question", tau_que=1.0) for r in (5, 20)]
    # The two uniform-rate ablations again, with the question kept whole.  Tests
    # whether the paper's Table 3 rows can only come from an uncompressed question.
    S += [
        _ours(5, group="ablation", suffix="_no_budget_ctrl_keep_question", use_budget_controller=False, keep_question=True),
        _ours(5, group="ablation", suffix="_no_dynamic_ratio_keep_question", dynamic_ratio=False, keep_question=True),
    ]
    # Table 5 + alignment study with other small LMs
    for lm in ("gpt2", "gpt2-alpaca", "qwen2.5-0.5b-instruct", "qwen2.5-0.5b"):
        S += [_ours(r, lm, group="small_lm") for r in main_ratios]
    # Figure 3 curve
    S += [_ours(r, group="curve") for r in (2, 3)]  # low ratios, also used by the latency study
    for r in (10, 25, 30):
        S.append(_ours(r, group="curve"))
        S.append(Setting(f"selective_context_{r}x", "curve", "selective_context", r, DEFAULT_SMALL_LM, {"unit": "phrase"}))
        S.append(Setting(f"sentence_selection_{r}x", "curve", "sentence", r, DEFAULT_SMALL_LM, {"order": "ppl"}))
    # Generation-based baseline (needs the target LLM, see scripts/llm_generation_baseline.py)
    for r in (5, 20):
        for instr_id in (3, 6):  # Appendix C instructions #4 and #7
            S.append(Setting(f"llm_generation_i{instr_id + 1}_{r}x", "llm_gen", "llm_generation", r, None, {"instruction": instr_id}))
    return S


def get_settings(groups: Optional[List[str]] = None, names: Optional[List[str]] = None) -> List[Setting]:
    out = all_settings()
    if groups:
        out = [s for s in out if s.group in groups]
    if names:
        out = [s for s in out if s.name in names]
    return out


# ---------------------------------------------------------------------- #
# Prompt construction
# ---------------------------------------------------------------------- #
def full_context(demos: List[str]) -> str:
    return SEP.join([INSTRUCTION] + list(demos))


def build_prompts(setting: Setting, demos: List[str], questions: List[Dict], lm: Optional[SmallLM] = None) -> tuple[list, dict]:
    """Return ``(rows, meta)`` for one setting.

    ``rows``: one dict per question with the final prompt and token counts.
    ``meta``: compression time, rates, selected demonstrations, etc.
    """
    t0 = time.perf_counter()
    meta: dict = {"setting": asdict(setting), "small_lm_path": SMALL_LMS.get(setting.small_lm or "", None)}
    q_texts = [format_question(q["question"]) for q in questions]
    m = setting.method

    if m == "full":
        ctx = full_context(demos)
    elif m == "zero_shot":
        ctx = INSTRUCTION
    elif m == "k_shot":
        ctx = B.k_shot(INSTRUCTION, demos, setting.params.get("n", 1))
    elif m == "stopwords":
        ctx = B.remove_stopwords(full_context(demos))
    else:
        assert lm is not None, f"{setting.name} needs a small LM"
        l_ctx = lm.count_tokens(full_context(demos))
        target_gpt = gpt35_tokens(full_context(demos)) / setting.ratio  # paper's unit: GPT-3.5 tokens
        budget = l_ctx / setting.ratio  # first guess, in small-LM tokens
        p = dict(setting.params)
        keep_trace = p.pop("trace", False)
        lq = round(sum(lm.count_tokens(q) for q in q_texts) / max(1, len(q_texts)))

        def make_ctx(budget):
            """Compress instruction + demonstrations to ``budget`` small-LM tokens."""
            if m == "selective_context":
                ctx, unit = B.selective_context(lm, INSTRUCTION, demos, budget, p.get("unit", "phrase"))
                return ctx, {"unit_used": unit}
            if m == "sentence":
                return B.sentence_selection(lm, INSTRUCTION, demos, budget, p.get("order", "ppl")), {}
            if m == "random_tokens":
                return B.random_tokens(lm, INSTRUCTION, demos, budget), {}
            if m == "llmlingua":
                comp = LLMLingua(lm, LLMLinguaConfig(**p))
                plan = comp.prepare(INSTRUCTION, demos, target_token=budget + lq, question_tokens=lq, keep_trace=keep_trace)
                ctx = SEP.join(x for x in (plan.instruction, plan.demonstrations) if x.strip())
                return ctx, {"comp": comp, "plan": plan}
            raise ValueError(f"method {m!r} is not built here")

        # Budget calibration (see utils.calibrate_budget).  Every budgeted method
        # gets the same treatment, so comparisons happen at matched true ratios.
        ctx, extra, history = calibrate_budget(make_ctx, budget, target_gpt)
        meta["calibration"] = history
        meta["target_gpt35_tokens"] = target_gpt
        meta["mean_question_tokens_small_lm"] = lq
        if "unit_used" in extra:
            meta["unit_used"] = extra["unit_used"]
        if m == "llmlingua":
            comp, plan = extra["comp"], extra["plan"]
            meta["plan"] = plan.summary()
            if keep_trace:
                meta["trace"] = [(t.component, lm.decode([t.token_id]), t.loss, t.kept) for t in plan.trace]
            q_texts = [comp.compress_question(plan, q).question for q in q_texts]

    rows = []
    ctx_tok = gpt35_tokens(ctx)
    for q, qt in zip(questions, q_texts):
        prompt = SEP.join(p for p in (ctx, qt) if p.strip())
        rows.append({
            "idx": q["idx"], "gold": q["gold"], "prompt": prompt,
            "ctx_tokens": ctx_tok,                 # GPT-3.5 tokens excluding the question (paper's "Tokens")
            "prompt_tokens": gpt35_tokens(prompt),  # GPT-3.5 tokens of the full prompt
        })
    meta["context"] = ctx
    meta["ctx_tokens"] = ctx_tok
    meta["compress_seconds"] = time.perf_counter() - t0
    meta["n"] = len(rows)
    return rows, meta
