#!/usr/bin/env python
"""
Stage 2: send the prompts of every setting to the black-box target LLM and
score the answers (Exact Match).

Reads   <prompts>/<setting>.jsonl          (from scripts/compress.py)
Writes  <out>/<setting>.jsonl               one line per question:
            idx, gold, pred, correct, generation, target_prompt_tokens,
            completion_tokens

Progress is flushed every ``--chunk`` questions and finished questions are
skipped on restart, so a Colab disconnect costs at most one chunk.

Examples
--------
    # Colab T4, vLLM, 4-bit AWQ Qwen2.5-7B-Instruct (default)
    python scripts/infer.py --prompts results/prompts --out results/generations/qwen2.5-7b

    # without vLLM (slower): Hugging Face generate, 4-bit bitsandbytes
    python scripts/infer.py --backend hf --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit

    # any OpenAI-compatible server (e.g. Ollama on a laptop)
    OPENAI_BASE_URL=http://localhost:11434/v1 python scripts/infer.py --backend openai --model qwen2.5:3b
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro.gsm8k import extract_answer, is_correct  # noqa: E402
from llmlingua_repro.target_llm import make_target  # noqa: E402
from llmlingua_repro.utils import append_jsonl, batched, read_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="results/prompts")
    ap.add_argument("--out", default="results/generations/qwen2.5-7b-instruct")
    ap.add_argument("--settings", nargs="*", default=None, help="default: every prompt file found")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "openai"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--quantization", default=None, help="vLLM quantization, e.g. awq (auto-detected if omitted)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--load-in-4bit", action="store_true", help="hf backend only")
    ap.add_argument("--batch-size", type=int, default=8, help="hf backend only")
    ap.add_argument("--no-chat", action="store_true", help="raw completion instead of chat template")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions of each setting")
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    pdir, odir = Path(args.prompts), Path(args.out)
    files = sorted(p for p in pdir.glob("*.jsonl"))
    if args.settings:
        files = [p for p in files if p.stem in args.settings]
    files = [p for p in files if (pdir / f"{p.stem}.meta.json").exists()]  # complete ones only

    work = []
    for p in files:
        rows = read_jsonl(p)[: args.limit]
        finished = {r["idx"] for r in read_jsonl(odir / p.name)}
        todo = [r for r in rows if r["idx"] not in finished]
        if todo:
            work.append((p.stem, todo))
    print(f"{len(work)} settings with pending questions: {[(n, len(t)) for n, t in work]}")
    if not work:
        return

    kw = {"chat": not args.no_chat}
    if args.backend == "vllm":
        kw.update(quantization=args.quantization, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem)
    elif args.backend == "hf":
        kw.update(load_in_4bit=args.load_in_4bit, batch_size=args.batch_size)
    target = make_target(args.backend, args.model, **kw)

    for name, todo in work:
        t0, n_ok, n = time.perf_counter(), 0, 0
        for chunk in batched(todo, args.chunk):
            gens = target.generate([r["prompt"] for r in chunk], max_tokens=args.max_tokens)
            out = []
            for r, g in zip(chunk, gens):
                if "answer_text" in r:  # log experiment: exact string must appear in the answer
                    pred = g.text.strip().split("\n")[0]
                    norm = lambda s: "".join(s.lower().split())
                    ok = norm(r["answer_text"]) in norm(g.text)
                else:  # GSM8K: final number, exact match
                    pred = extract_answer(g.text)
                    ok = is_correct(pred, r["gold"])
                n_ok += ok
                n += 1
                out.append({"idx": r["idx"], "gold": r["gold"], "pred": pred, "correct": ok,
                            "generation": g.text, "target_prompt_tokens": g.prompt_tokens,
                            "completion_tokens": g.completion_tokens})
            append_jsonl(odir / f"{name}.jsonl", out)
            print(f"[{name}] {n}/{len(todo)} done, running EM {100 * n_ok / n:.2f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
