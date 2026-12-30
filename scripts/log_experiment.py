#!/usr/bin/env python
"""
Extension experiment: LLMLingua on redundant, unstructured text (server logs).

See ``llmlingua_repro/synthetic_logs.py`` for the benchmark.

Step 1, build compressed prompts and measure answer *retention*
(target-free, runs on a CPU with a small model):

    python scripts/log_experiment.py build --small-lm qwen2.5-0.5b --n 100

Step 2 (optional, GPU), ask the target LLM:

    python scripts/infer.py --prompts results/logs/prompts --out results/logs/generations

Step 3, report:

    python scripts/log_experiment.py report

Compared methods (ratios measured on the log, question kept intact):

* ``full``                 - uncompressed log
* ``llmlingua``            - the paper's method; log blocks play the role of demonstrations
* ``llmlingua_question``   - our extension: question-aware block ranking in the budget controller
* ``itpc_only``            - LLMLingua w/o budget controller (pure token-level)
* ``selective_context``    - Li (2023), word-level units
* ``random_tokens``        - random token dropping
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Long logs (~5.5k Llama tokens) leave little room next to a 7B fp16 model on a
# 16 GB T4; letting the CUDA allocator grow segments avoids fragmentation OOMs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro import LLMLingua, LLMLinguaConfig, SmallLM  # noqa: E402
from llmlingua_repro import baselines as B  # noqa: E402
from llmlingua_repro.experiments import SMALL_LMS  # noqa: E402
from llmlingua_repro.synthetic_logs import INSTRUCTION, QUESTION_TEMPLATE, make_dataset  # noqa: E402
from llmlingua_repro.utils import append_jsonl, calibrate_budget, gpt35_tokens, read_json, read_jsonl, write_json  # noqa: E402

SEP = "\n\n"
METHODS = ["llmlingua", "llmlingua_question", "itpc_only", "selective_context", "random_tokens"]


def compress_one(method, lm, sample, ratio):
    """Compress one log to ``ratio`` (GPT-3.5 tokens, budget-calibrated like GSM8K)."""
    blocks, q = sample["blocks"], QUESTION_TEMPLATE.format(question=sample["question"])
    ctx_full = SEP.join([INSTRUCTION, "\n".join(blocks)])
    target_gpt = gpt35_tokens(ctx_full) / ratio
    lq = lm.count_tokens(q)

    def make_ctx(budget):
        if method.startswith("llmlingua") or method == "itpc_only":
            cfg = LLMLinguaConfig(
                ranking="question" if method == "llmlingua_question" else "ppl",
                use_budget_controller=method != "itpc_only",
                demo_sep="\n",  # log blocks are consecutive lines, not separate examples
            )
            comp = LLMLingua(lm, cfg)
            plan = comp.prepare(INSTRUCTION, blocks, budget + lq, lq, question=q)
            ctx = SEP.join(p for p in (plan.instruction, plan.demonstrations) if p.strip())
            return ctx, comp.compress_question(plan, q).question
        if method == "selective_context":
            return B.selective_context(lm, INSTRUCTION, blocks, budget, unit="word", sep="\n")[0], q
        if method == "random_tokens":
            return B.random_tokens(lm, INSTRUCTION, blocks, budget, seed=sample["idx"], sep="\n"), q
        raise ValueError(method)

    ctx, q_out, _ = calibrate_budget(make_ctx, lm.count_tokens(ctx_full) / ratio, target_gpt)
    return ctx, q_out


def build(args):
    """Build one prompt file per (method, ratio).

    Resumable at the level of single logs: every compressed log is appended to
    ``<setting>.jsonl`` as soon as it is done, so a disconnect loses at most one
    log, and rerunning continues where it stopped.  The ``.meta.json`` is written
    once all ``--n`` logs exist.  Logs are generated from fixed seeds, so the
    first 40 logs of ``--n 40`` are exactly the first 40 of ``--n 100``: a setting
    built earlier with more logs is reused as it is.
    """
    out = Path(args.out)
    data = make_dataset(args.n)
    # uncompressed reference
    have = {r["idx"] for r in read_jsonl(out / "full.jsonl")}
    missing = [s for s in data if s["idx"] not in have]
    if missing or not (out / "full.meta.json").exists():
        rows = []
        for s in missing:
            ctx = SEP.join([INSTRUCTION, "\n".join(s["blocks"])])
            rows.append(_row(s, ctx, QUESTION_TEMPLATE.format(question=s["question"])))
        append_jsonl(out / "full.jsonl", rows)
        rows = read_jsonl(out / "full.jsonl")
        write_json(out / "full.meta.json", {"n": len(rows), "ctx_tokens": sum(r["ctx_tokens"] for r in rows) / len(rows)})

    lm = None  # loaded only if something is left to build
    for ratio in args.ratios:
        for m in args.methods:
            name = f"{m}_{ratio:g}x"
            jl, meta = out / f"{name}.jsonl", out / f"{name}.meta.json"
            done = {r["idx"] for r in read_jsonl(jl)}
            todo = [s for s in data if s["idx"] not in done]
            if not todo and meta.exists():
                continue
            if todo and lm is None:
                lm = SmallLM(args.small_lm_path or SMALL_LMS.get(args.small_lm, args.small_lm), device=args.device)
                lm.max_context = min(lm.max_context, args.max_context)  # a cap, never above the model's own window
            t0 = time.perf_counter()
            for i, s in enumerate(todo, 1):
                ctx, q = compress_one(m, lm, s, ratio)
                append_jsonl(jl, [_row(s, ctx, q)])  # saved right away
                if i % 10 == 0 or i == len(todo):
                    el = time.perf_counter() - t0
                    print(f"  [{name}] {len(done) + i}/{len(data)} logs ({el / i:.0f}s per log)", flush=True)
            dt = time.perf_counter() - t0
            ids = {s["idx"] for s in data}
            rows = [r for r in read_jsonl(jl) if r["idx"] in ids]
            ret = 100 * sum(r["retained"] for r in rows) / len(rows)
            ret_core = 100 * sum(r["retained_core"] for r in rows) / len(rows)
            write_json(meta, {"method": m, "ratio": ratio, "small_lm": args.small_lm, "n": len(rows),
                              "seconds": dt, "seconds_per_log": dt / max(1, len(todo)),
                              "max_context": lm.max_context if lm else args.max_context,
                              "retention": ret, "retention_core": ret_core,
                              "ctx_tokens": sum(r["ctx_tokens"] for r in rows) / len(rows)})
            print(f"[{name}] retention strict {ret:.1f}% / core {ret_core:.1f}%  ({dt:.0f}s)", flush=True)


def _row(s, ctx, q):
    prompt = SEP.join([ctx, q])
    return {"idx": s["idx"], "gold": s["answer"], "answer_text": s["answer"], "needle": s["needle"],
            "prompt": prompt, "ctx_tokens": gpt35_tokens(ctx), "prompt_tokens": gpt35_tokens(prompt),
            "retained": s["answer"] in ctx,                                   # strict: verbatim
            "retained_core": s["answer_core"] in "".join(ctx.split())}        # relaxed: core value, spaces ignored


def report(args):
    """Table of ratio / retention / target accuracy, over the first ``--n`` logs only
    (settings may hold more logs than others if they were built with a larger ``--n``)."""
    pdir, gdir = Path(args.out), Path(args.gens)
    ids = {s["idx"] for s in make_dataset(args.n)}

    def load(path):
        return [r for r in read_jsonl(path) if r["idx"] in ids]

    full_rows = load(pdir / "full.jsonl")
    full = sum(r["ctx_tokens"] for r in full_rows) / len(full_rows)
    lines = [f"First {args.n} logs.", "",
             "| setting | ratio | ctx tokens | answer kept verbatim (%) | answer core kept (%) | target QA acc (%) |",
             "|---|---|---|---|---|---|"]
    for meta_f in sorted(pdir.glob("*.meta.json")):
        name = meta_f.name[: -len(".meta.json")]
        rows = load(pdir / f"{name}.jsonl")
        gens = load(gdir / f"{name}.jsonl")
        if not rows:
            continue
        ctx = sum(r["ctx_tokens"] for r in rows) / len(rows)
        ret = 100 * sum(r["retained"] for r in rows) / len(rows)
        core = 100 * sum(r.get("retained_core", r["retained"]) for r in rows) / len(rows)
        acc = f"{100 * sum(g['correct'] for g in gens) / len(gens):.1f}" if gens else "-"
        lines.append(f"| {name} | {full / ctx:.1f}x | {ctx:.0f} | {ret:.1f} | {core:.1f} | {acc} |")
    md = "### Log compression (extension)\n\n" + "\n".join(lines) + "\n"
    Path(args.out).parent.joinpath("logs_table.md").write_text(md, encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "report"])
    ap.add_argument("--small-lm", default="qwen2.5-0.5b")
    ap.add_argument("--small-lm-path", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--ratios", type=float, nargs="*", default=[5, 10])
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-context", type=int, default=4096,
                    help="cap on the small-LM window for scoring long logs (lower it if a T4 runs out of memory)")
    ap.add_argument("--out", default="results/logs/prompts")
    ap.add_argument("--gens", default="results/logs/generations")
    args = ap.parse_args()
    build(args) if args.cmd == "build" else report(args)


if __name__ == "__main__":
    main()
