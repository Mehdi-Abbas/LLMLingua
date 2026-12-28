#!/usr/bin/env python
"""
"GPT4-Generation" baseline (Table 2): an LLM is *asked* to shorten the
demonstrations with one of the Appendix C instructions.

The paper used GPT-4 and reported the best of ten instructions.  Without a
GPT-4 budget we let the target LLM itself do the rewrite, which is an honest
but weaker stand-in (see the report).  The compressed demonstrations are
produced once per (instruction, ratio) and written as a normal prompt file,
so ``scripts/infer.py`` evaluates them like any other setting.

    python scripts/llm_generation_baseline.py --out results/prompts
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro.baselines import LLM_GENERATION_INSTRUCTIONS  # noqa: E402
from llmlingua_repro.experiments import SEP, full_context, get_settings  # noqa: E402
from llmlingua_repro.gsm8k import INSTRUCTION, format_question, load_demonstrations, load_gsm8k  # noqa: E402
from llmlingua_repro.target_llm import make_target  # noqa: E402
from llmlingua_repro.utils import append_jsonl, gpt35_tokens, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/prompts")
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    settings = [s for s in get_settings(["llm_gen"]) if not (out / f"{s.name}.meta.json").exists()]
    if not settings:
        print("nothing to do")
        return
    demos = load_demonstrations()
    demo_text = SEP.join(demos)
    full_tokens = gpt35_tokens(full_context(demos))
    questions = load_gsm8k("test", limit=args.limit)

    kw = {"max_model_len": 6144} if args.backend == "vllm" else {}
    target = make_target(args.backend, args.model, **kw)

    requests = []
    for s in settings:
        budget = round(full_tokens / s.ratio)
        instr = LLM_GENERATION_INSTRUCTIONS[s.params["instruction"]].format(pct=round(100 / s.ratio), tokens=budget)
        requests.append(f"{instr}\n\n{demo_text}")
    t0 = time.perf_counter()
    gens = target.generate(requests, max_tokens=1500, stop=[])
    dt = time.perf_counter() - t0

    for s, req, g in zip(settings, requests, gens):
        ctx = SEP.join([INSTRUCTION, g.text.strip()])
        ctx_tok = gpt35_tokens(ctx)
        rows = []
        for q in questions:
            prompt = SEP.join([ctx, format_question(q["question"])])
            rows.append({"idx": q["idx"], "gold": q["gold"], "prompt": prompt,
                         "ctx_tokens": ctx_tok, "prompt_tokens": gpt35_tokens(prompt)})
        append_jsonl(out / f"{s.name}.jsonl", rows)
        write_json(out / f"{s.name}.meta.json", {
            "setting": vars(s), "request": req, "context": ctx, "ctx_tokens": ctx_tok,
            "compress_seconds": dt / len(settings), "compressor_llm": args.model, "n": len(rows)})
        print(f"[{s.name}] {ctx_tok} tokens ({full_tokens / ctx_tok:.1f}x)")


if __name__ == "__main__":
    main()
