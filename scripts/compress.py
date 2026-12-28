#!/usr/bin/env python
"""
Stage 1: build the (compressed) prompts for every experimental setting.

For each selected setting this writes

    <out>/<setting>.jsonl       one line per GSM8K question: prompt, gold, token counts
    <out>/<setting>.meta.json   compression time, rates, selected demos, token trace, ...

Settings that are already complete are skipped, so the script can be rerun
after a Colab disconnect.  Only the small LM needed by the chosen settings
is loaded.

Examples
--------
    # reference prompts (no model needed) + everything that uses the default 7B small LM
    python scripts/compress.py --groups reference main baseline ablation curve

    # Table 5: GPT-2 small as the small LM
    python scripts/compress.py --groups small_lm --small-lm gpt2

    # quick local CPU check on 20 questions
    python scripts/compress.py --groups main --small-lm gpt2 --limit 20 --out results/prompts_debug
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro.experiments import DEFAULT_SMALL_LM, SMALL_LMS, build_prompts, get_settings  # noqa: E402
from llmlingua_repro.gsm8k import load_demonstrations, load_gsm8k  # noqa: E402
from llmlingua_repro.experiments import full_context  # noqa: E402
from llmlingua_repro.utils import append_jsonl, gpt35_tokens, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="*", default=None, help="setting groups (see experiments.py)")
    ap.add_argument("--settings", nargs="*", default=None, help="explicit setting names")
    ap.add_argument("--small-lm", default=None,
                    help=f"only build settings that use this small-LM alias {list(SMALL_LMS)}; "
                         f"default: settings of the default LM ({DEFAULT_SMALL_LM}) plus model-free ones")
    ap.add_argument("--small-lm-path", default=None, help="override the HF id / local path of the small LM")
    ap.add_argument("--out", default="results/prompts")
    ap.add_argument("--limit", type=int, default=None, help="use a fixed random subset of GSM8K test")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--force", action="store_true", help="rebuild even if output exists")
    args = ap.parse_args()

    settings = [s for s in get_settings(args.groups, args.settings) if s.method != "llm_generation"]
    wanted_lm = args.small_lm or DEFAULT_SMALL_LM
    settings = [s for s in settings if s.small_lm in (None, wanted_lm)]
    if args.small_lm and args.small_lm != DEFAULT_SMALL_LM:
        settings = [s for s in settings if s.small_lm == args.small_lm]  # model-free ones are built once
    out = Path(args.out)

    def done(s) -> bool:
        meta = out / f"{s.name}.meta.json"
        return meta.exists() and not args.force

    todo = [s for s in settings if not done(s)]
    print(f"{len(settings)} settings selected, {len(todo)} to build: {[s.name for s in todo]}")
    if not todo:
        return

    questions = load_gsm8k("test", limit=args.limit)
    demos = load_demonstrations()

    full_tokens = gpt35_tokens(full_context(demos))
    lm = None
    if any(s.small_lm for s in todo):
        from llmlingua_repro.small_lm import SmallLM

        path = args.small_lm_path or SMALL_LMS[wanted_lm]
        print(f"loading small LM {wanted_lm} -> {path}")
        lm = SmallLM(path, device=args.device, dtype=args.dtype, load_in_8bit=args.load_in_8bit)

    for s in todo:
        print(f"[{s.name}] building ...", flush=True)
        rows, meta = build_prompts(s, demos, questions, lm)
        jl = out / f"{s.name}.jsonl"
        if jl.exists():
            jl.unlink()
        append_jsonl(jl, rows)
        write_json(out / f"{s.name}.meta.json", meta)  # written last = completion marker
        print(f"[{s.name}] ctx_tokens={meta['ctx_tokens']} ({full_tokens / max(1, meta['ctx_tokens']):.1f}x) "
              f"in {meta['compress_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
