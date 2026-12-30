#!/usr/bin/env python
"""
End-to-end latency, the reproduction of Table 6 ("Latency (s) comparison on GSM8K").

The paper measures, per request, (a) the LLMLingua compression time and
(b) the target LLM's end-to-end time, at compression ratios 1x/2x/5x/10x.
On a single free T4 the 7B small LM and the 7B target do not fit in memory
together, so the two parts are measured separately and added up:

* compression time per request comes from stage 1
  (``meta.plan.prepare_seconds``, i.e. compressing one full prompt from scratch),
* target time per request is measured here with **batch size 1**
  (one request at a time, as an API user would experience it).

    python scripts/latency.py --n 50
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro.target_llm import make_target  # noqa: E402
from llmlingua_repro.utils import read_json, read_jsonl, write_json  # noqa: E402

DEFAULT = ["full_shot", "llmlingua_2x", "llmlingua_5x", "llmlingua_10x", "llmlingua_20x"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="results/prompts")
    ap.add_argument("--settings", nargs="*", default=DEFAULT)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--backend", default="vllm")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--out", default="results/latency.json")
    ap.add_argument("--force", action="store_true", help="measure again even if --out exists")
    args = ap.parse_args()

    # Like the other stages, do not redo finished work on a notebook "Run all".
    # The file is written only after every setting is measured, so if it exists it is complete.
    if Path(args.out).exists() and not args.force:
        print(f"{args.out} already exists, skipping (use --force to measure again)")
        return

    target = make_target(args.backend, args.model)
    target.generate(["Warm-up: what is 2+2?"], max_tokens=8)  # exclude CUDA graph capture etc.

    report = {}
    for name in args.settings:
        p = Path(args.prompts) / f"{name}.jsonl"
        if not p.exists():
            print("missing", p)
            continue
        rows = read_jsonl(p)[: args.n]
        meta = read_json(Path(args.prompts) / f"{name}.meta.json")
        comp = (meta.get("plan") or {}).get("prepare_seconds", 0.0)
        secs, outs = [], []
        for r in rows:
            t0 = time.perf_counter()
            g = target.generate([r["prompt"]])[0]
            secs.append(time.perf_counter() - t0)
            outs.append(g.completion_tokens)
        report[name] = {
            "target_seconds": statistics.mean(secs),
            "compression_seconds": comp,
            "end_to_end_seconds": statistics.mean(secs) + comp,
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rows),
            "mean_completion_tokens": statistics.mean(outs),
        }
        print(name, report[name], flush=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
