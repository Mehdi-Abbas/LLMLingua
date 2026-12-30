#!/usr/bin/env python
"""
A one-minute demo of LLMLingua on a laptop CPU: compress the GSM8K prompt for one
question and print what every stage decided.

    python scripts/demo.py                     # GPT-2 small, 20x
    python scripts/demo.py --ratio 5
    python scripts/demo.py --small-lm Qwen/Qwen2.5-0.5B --keep-question

No GPU and no target LLM are needed: this shows the *compression* only.  The full
experiments (compress -> infer -> analyze) are in notebooks/LLMLingua_Colab.ipynb.
"""

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro import LLMLingua, LLMLinguaConfig, SmallLM  # noqa: E402
from llmlingua_repro.experiments import SEP, full_context  # noqa: E402
from llmlingua_repro.gsm8k import INSTRUCTION, format_question, load_demonstrations  # noqa: E402
from llmlingua_repro.utils import gpt35_tokens  # noqa: E402

QUESTION = ("Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 "
            "in repairs. This increased the value of the house by 150%. How much profit did he make?")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--small-lm", default="gpt2", help="any Hugging Face causal LM")
    ap.add_argument("--ratio", type=float, default=20, help="compression ratio, e.g. 5, 14, 20")
    ap.add_argument("--keep-question", action="store_true", help="never compress the question (official-code behaviour)")
    ap.add_argument("--question", default=QUESTION)
    args = ap.parse_args()

    demos = load_demonstrations()               # the paper's 8 worked examples
    question = format_question(args.question)   # "Question: ...\nLet's think step by step"
    print(f"original prompt: {gpt35_tokens(full_context(demos))} GPT-3.5 tokens of instruction + "
          f"{len(demos)} demonstrations, plus the question\n")

    lm = SmallLM(args.small_lm)                 # stage 0: the small LM that scores every token
    comp = LLMLingua(lm, LLMLinguaConfig(keep_question=args.keep_question))

    # The ratio is defined on instruction + demonstrations (the paper's convention); the budget given
    # to LLMLingua covers the whole prompt, so the question's length is added (as in experiments.py).
    # The experiments also calibrate this budget to GPT-3.5 tokens; the demo skips that step.
    lq = lm.count_tokens(question)
    plan = comp.prepare(INSTRUCTION, demos, lm.count_tokens(full_context(demos)) / args.ratio + lq, lq)
    b = plan.budget
    print("stage I - budget controller (Algorithm 1)")
    print(f"  demonstrations ranked by perplexity: {b.ranking}")
    print(f"  coarse budget k*tau_dems*L_dems = {b.coarse_budget:.0f} tokens -> kept demonstrations {plan.selected_demos}")
    print(f"  delta_tau (Eq. 3) = {b.delta_tau:.3f}")
    print(f"  rates: instruction {plan.rate_ins:.2f}, demonstrations {plan.rate_dems:.2f}, question {plan.rate_que:.2f}\n")

    res = comp.compress_question(plan, question)  # stage II for the question, on the cached prefix
    print("stage II - iterative token-level compression (Algorithm 2), result:")
    print(textwrap.indent(textwrap.fill(res.compressed_prompt, 100), "  "))
    ctx = SEP.join(p for p in (plan.instruction, plan.demonstrations) if p.strip())
    print(f"\ncontext: {gpt35_tokens(ctx)} GPT-3.5 tokens "
          f"({gpt35_tokens(full_context(demos)) / max(1, gpt35_tokens(ctx)):.1f}x), "
          f"compression took {plan.prepare_seconds + res.seconds:.1f}s")
    if res.question != question:
        print(f"note: the question was compressed too -> {res.question!r}")


if __name__ == "__main__":
    main()
