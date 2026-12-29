"""
compressor.py
=============

The complete **LLMLingua** pipeline (Figure 1 of the paper):

    0. Distribution alignment  - choice / fine-tuning of the small LM
                                 (see ``scripts/train_alignment.py``)
    I. Budget controller       - ``budget_controller.py`` (Algorithm 1)
    II. ITPC                   - ``itpc.py`` (Algorithm 2)
    III. Execution             - the compressed prompt goes to the black-box
                                 LLM (``target_llm.py``)

:class:`LLMLingua` glues stages I and II together and exposes switches for
every ablation in Table 3 of the paper:

=====================================================  =========================================
Paper ablation (Table 3)                               ``LLMLinguaConfig`` setting
=====================================================  =========================================
w/o Iterative Token-level Prompt Compression           ``iterative=False``
w/o Budget Controller                                  ``use_budget_controller=False``
w/o Dynamic Compression Ratio                          ``dynamic_ratio=False``
w/ Random Selection in Budget Controller               ``ranking="random"``
w/o Distribution Alignment                             use a non-instruction-tuned small LM
w/ Remove Stop Words                                   ``baselines.remove_stopwords``
=====================================================  =========================================

Shared-prefix optimisation
--------------------------
In GSM8K every test question uses the same instruction and the same eight
demonstrations, and the budget controller ranks the demonstrations without
looking at the question.  The instruction and demonstrations are therefore
compressed **once** (:meth:`LLMLingua.prepare`).  Each question is then
compressed conditioned on that cached, compressed prefix
(:meth:`LLMLingua.compress_question`), which is exactly what Algorithm 2
would compute for the last segment(s) of the prompt.  The only
approximation is that Eq. 2/3 need ``L_que`` *before* the question is
known.  We use the mean GSM8K test-question length (passed as
``question_tokens``); the question rate is then fixed and applied to every
question.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional, Sequence

from .budget_controller import BudgetDecision, run_budget_controller
from .itpc import TokenTrace, compress_component
from .small_lm import PrefixState, SmallLM


@dataclass
class LLMLinguaConfig:
    """Hyper-parameters.  Defaults follow Section 5.1 'Implementation Details'."""

    k: float = 2.0               # granular control coefficient
    tau_ins: float = 0.85        # pre-defined compression rate of the instruction
    tau_que: float = 0.9         # pre-defined compression rate of the question
    segment_size: int = 100      # ITPC segment length
    # --- ablation switches (Table 3) ---
    use_budget_controller: bool = True
    iterative: bool = True
    dynamic_ratio: bool = True
    ranking: str = "ppl"         # "ppl" (paper), "random" (ablation), "question" (our extension)
    seed: int = 0
    # Never compress the question, whatever the other switches say (the official
    # code's behaviour).  With the uniform-rate ablations this keeps the question
    # whole and spreads the budget over instruction + demonstrations only.
    keep_question: bool = False
    # --- formatting ---
    demo_sep: str = "\n\n"       # between demonstrations
    component_sep: str = "\n\n"  # between instruction / demonstrations / question


@dataclass
class CompressionPlan:
    """Compressed instruction + demonstrations, reusable for many questions."""

    instruction: str               # compressed instruction text
    demonstrations: str            # compressed demonstrations text
    rate_ins: float
    rate_dems: float
    rate_que: float
    selected_demos: List[int]
    origin_ctx_tokens: int         # small-LM tokens of original instruction+demonstrations
    compressed_ctx_tokens: int     # small-LM tokens kept from instruction+demonstrations
    budget: Optional[BudgetDecision]
    prepare_seconds: float
    trace: List[TokenTrace] = field(default_factory=list)
    state: Optional[PrefixState] = None  # scorer state right before the question

    def summary(self) -> dict:
        """JSON-friendly view.  Built field by field on purpose: ``asdict`` would
        deep-copy ``state`` and, through it, the whole small LM."""
        skip = ("trace", "state", "budget")
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in skip}
        if self.budget is not None:
            d["budget"] = asdict(self.budget)  # plain numbers and lists only
        return d


@dataclass
class CompressionResult:
    compressed_prompt: str
    instruction: str
    demonstrations: str
    question: str
    origin_tokens: int
    compressed_tokens: int
    seconds: float

    @property
    def ratio(self) -> float:
        return self.origin_tokens / max(1, self.compressed_tokens)


class LLMLingua:
    """Coarse-to-fine prompt compressor.

    Example
    -------
    >>> lm = SmallLM("gpt2")
    >>> comp = LLMLingua(lm)
    >>> res = comp.compress("Follow the examples.", demos, "Question: ...", rate=0.2)
    >>> res.compressed_prompt
    """

    def __init__(self, lm: SmallLM, config: Optional[LLMLinguaConfig] = None) -> None:
        self.lm = lm
        self.cfg = config or LLMLinguaConfig()
        self._ppl_cache: dict[tuple, List[float]] = {}

    # ------------------------------------------------------------------ #
    def _demo_ppl(self, demonstrations: Sequence[str]) -> List[float]:
        """Demonstration perplexities, cached because they never change."""
        key = tuple(demonstrations)
        if key not in self._ppl_cache:
            self._ppl_cache[key] = [self.lm.sequence_ppl(d) for d in demonstrations]
        return self._ppl_cache[key]

    def _rates(
        self, target: float, l_ins: int, l_que: int, demonstrations: Sequence[str], question: str = ""
    ) -> tuple[list[int], float, float, float, Optional[BudgetDecision]]:
        """Decide which demonstrations survive and the per-component rates."""
        cfg, lm = self.cfg, self.lm
        sep_len = lm.count_tokens(cfg.demo_sep)
        all_idx = list(range(len(demonstrations)))

        clip = lambda x: float(min(1.0, max(0.0, x)))

        if not cfg.use_budget_controller or not demonstrations:
            # Ablation ii: plain ITPC with one compression rate for everything
            # (for the instruction and demonstrations only, if keep_question).
            l_dems = lm.count_tokens(cfg.demo_sep.join(demonstrations))
            if cfg.keep_question:
                r = clip((target - l_que) / max(1, l_ins + l_dems))
                return all_idx, r, r, 1.0, None
            r = target / max(1, l_ins + l_dems + l_que)
            return all_idx, r, r, r, None

        decision = run_budget_controller(
            lm, demonstrations, target, l_ins, l_que,
            tau_ins=cfg.tau_ins, tau_que=cfg.tau_que, k=cfg.k,
            ranking_method=cfg.ranking, seed=cfg.seed,
            cached_ppl=self._demo_ppl(demonstrations) if cfg.ranking == "ppl" else None,
            separator_tokens=sep_len, question=question,
        )
        sel = decision.selected
        l_d = lm.count_tokens(cfg.demo_sep.join(demonstrations[i] for i in sel))

        if cfg.dynamic_ratio:
            # Eq. 6: instruction/question get their pre-defined rate plus the
            # left-over budget; the demonstrations absorb what remains of the
            # overall target so that the global budget tau*L is respected.
            r_ins = min(1.0, cfg.tau_ins + decision.delta_tau)
            r_que = 1.0 if cfg.keep_question else min(1.0, cfg.tau_que + decision.delta_tau)
            r_d = (target - r_ins * l_ins - r_que * l_que) / max(1, l_d)
        elif cfg.keep_question:
            # Ablation iii with the question kept: one rate for the rest.
            r_que = 1.0
            r_ins = r_d = (target - l_que) / max(1, l_ins + l_d)
        else:
            # Ablation iii: same rate for every component after demo selection.
            r_ins = r_que = r_d = target / max(1, l_ins + l_d + l_que)
        return sel, clip(r_ins), clip(r_d), clip(r_que), decision

    # ------------------------------------------------------------------ #
    def prepare(
        self,
        instruction: str,
        demonstrations: Sequence[str],
        target_token: float,
        question_tokens: int,
        keep_trace: bool = False,
        question: str = "",
    ) -> CompressionPlan:
        """Compress the instruction and demonstrations (question-independent part).

        Parameters
        ----------
        target_token:
            Token budget (small-LM tokenizer) for the *whole* prompt,
            question included, i.e. ``tau * L``.
        question_tokens:
            Expected question length ``L_que`` used by Eq. 2/3.
        question:
            Only needed for the question-aware ranking extension.
        """
        t0 = time.perf_counter()
        cfg, lm = self.cfg, self.lm
        ins_ids = lm.encode(instruction)
        sep_ids = lm.encode(cfg.component_sep)

        sel, r_ins, r_d, r_que, decision = self._rates(target_token, len(ins_ids), question_tokens, demonstrations, question)
        demo_text = cfg.demo_sep.join(demonstrations[i] for i in sel)
        demo_ids = lm.encode(demo_text)

        trace: List[TokenTrace] = [] if keep_trace else None
        state = lm.new_prefix()
        kept_ins = compress_component(state, ins_ids, r_ins, cfg.segment_size, cfg.iterative, "instruction", trace)
        if ins_ids:
            state.append(sep_ids)  # separators are structural and never dropped
        kept_d = compress_component(state, demo_ids, r_d, cfg.segment_size, cfg.iterative, "demonstrations", trace)
        if demo_ids:
            state.append(sep_ids)  # separator before the question

        origin_ctx = len(ins_ids) + len(lm.encode(cfg.demo_sep.join(demonstrations)))
        return CompressionPlan(
            instruction=lm.decode(kept_ins),
            demonstrations=lm.decode(kept_d),
            rate_ins=r_ins, rate_dems=r_d, rate_que=r_que,
            selected_demos=sel,
            origin_ctx_tokens=origin_ctx,
            compressed_ctx_tokens=len(kept_ins) + len(kept_d),
            budget=decision,
            prepare_seconds=time.perf_counter() - t0,
            trace=trace or [],
            state=state,
        )

    def compress_question(self, plan: CompressionPlan, question: str) -> CompressionResult:
        """Compress one question conditioned on the cached compressed prefix."""
        t0 = time.perf_counter()
        q_ids = self.lm.encode(question)
        if plan.rate_que >= 1.0 or not q_ids:
            kept_q = q_ids  # nothing to do, and no model call needed
        else:
            st = plan.state.clone()  # do not disturb the shared prefix
            kept_q = compress_component(st, q_ids, plan.rate_que, self.cfg.segment_size, self.cfg.iterative, "question")
        q_text = self.lm.decode(kept_q) if kept_q is not q_ids else question

        parts = [p for p in (plan.instruction, plan.demonstrations, q_text) if p.strip()]
        prompt = self.cfg.component_sep.join(parts)
        return CompressionResult(
            compressed_prompt=prompt,
            instruction=plan.instruction,
            demonstrations=plan.demonstrations,
            question=q_text,
            origin_tokens=plan.origin_ctx_tokens + len(q_ids),
            compressed_tokens=plan.compressed_ctx_tokens + len(kept_q),
            seconds=time.perf_counter() - t0,
        )

    def compress(
        self,
        instruction: str,
        demonstrations: Sequence[str],
        question: str = "",
        rate: Optional[float] = None,
        target_token: Optional[float] = None,
    ) -> CompressionResult:
        """One-shot API: compress a full prompt to ``rate`` or ``target_token``.

        ``rate`` is the paper's tau (compressed / original tokens), e.g.
        ``0.2`` for 5x compression.
        """
        if target_token is None:
            if rate is None:
                raise ValueError("give either rate or target_token")
            total = (
                self.lm.count_tokens(instruction)
                + self.lm.count_tokens(self.cfg.demo_sep.join(demonstrations))
                + self.lm.count_tokens(question)
            )
            target_token = rate * total
        plan = self.prepare(instruction, demonstrations, target_token, self.lm.count_tokens(question), question=question)
        res = self.compress_question(plan, question)
        res.seconds += plan.prepare_seconds
        return res
