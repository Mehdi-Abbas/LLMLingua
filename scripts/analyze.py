#!/usr/bin/env python
"""
Stage 3: aggregate generations into the paper's tables and figures.

Outputs (in ``--out``, default ``results/``):

* ``summary.csv``                - one row per setting (EM, tokens, ratio, ...)
* ``tables.md``                  - Table 2 / 3 / 5 / 6 / 7 analogues next to the paper's numbers
* ``fig_em_vs_ratio.png``        - Figure 3 analogue (EM vs compression ratio)
* ``fig_generation_length.png``  - Figure 2 analogue (generated length vs ratio)
* ``fig_token_trace_<s>.png``    - which tokens LLMLingua kept, coloured by surprisal

Statistics: besides EM we report a 95 % bootstrap confidence interval and an
exact McNemar test against full-shot on the *same* questions, because a
difference of 1-2 EM points on 1,319 questions is often not significant.
That matters when interpreting the paper's "Ours beats full-shot" claim.

    python scripts/analyze.py --gens results/generations/qwen2.5-7b-instruct
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llmlingua_repro.experiments import all_settings  # noqa: E402
from llmlingua_repro.utils import read_json, read_jsonl  # noqa: E402

# ----------------------------------------------------------------------------
# Numbers reported in the paper (GPT-3.5-Turbo-0301 target).  (EM, tokens, 1/tau)
# ----------------------------------------------------------------------------
PAPER = {
    "full_shot": (78.85, 2366, 1), "one_shot": (77.10, 422, 6), "zero_shot": (48.75, 11, 215),
    "llmlingua_5x": (79.08, 446, 5), "llmlingua_14x": (77.41, 171, 14), "llmlingua_20x": (77.33, 117, 20),
    "selective_context_5x": (53.98, 452, 5), "selective_context_14x": (52.99, 218, 11),
    "selective_context_20x": (44.20, 157, 15),
    "sentence_selection_14x": (72.33, 230, 10), "sentence_selection_20x": (66.67, 195, 12),
    "llm_generation_5x": (71.87, 496, 5), "llm_generation_14x": (68.61, 223, 11), "llm_generation_20x": (56.33, 188, 20),
    # Table 3 (1-shot constraint)
    "llmlingua_no_itpc_5x": (72.93, 453, 5), "llmlingua_no_budget_ctrl_5x": (73.62, 486, 5),
    "llmlingua_no_dynamic_ratio_5x": (77.26, 457, 5), "llmlingua_random_bc_5x": (72.78, 477, 5),
    "llmlingua_no_alignment_5x__llama2-7b": (78.62, 452, 5), "remove_stopwords": (76.27, 1882, 1.3),
    # Table 5 (GPT2-Alpaca small LM)
    "llmlingua_5x__gpt2-alpaca": (77.02, 447, 5), "llmlingua_14x__gpt2-alpaca": (76.42, 173, 14),
    "llmlingua_20x__gpt2-alpaca": (76.27, 128, 18),
}


def bootstrap_ci(xs, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(xs)
    if k == 0:
        return (float("nan"), float("nan"))
    means = sorted(sum(rng.choice(xs) for _ in range(k)) / k for _ in range(n))
    return 100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)]


def mcnemar_p(a, b):
    """Exact two-sided McNemar test on paired correctness vectors."""
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def load(gens_dir: Path, prompts_dir: Path):
    settings = {s.name: s for s in all_settings()}
    res = {}
    for f in sorted(gens_dir.glob("*.jsonl")):
        name = f.stem
        rows = {r["idx"]: r for r in read_jsonl(f)}
        pf = prompts_dir / f"{name}.jsonl"
        mf = prompts_dir / f"{name}.meta.json"
        prompts = {r["idx"]: r for r in read_jsonl(pf)} if pf.exists() else {}
        meta = read_json(mf) if mf.exists() else {}
        res[name] = {"setting": settings.get(name), "rows": rows, "prompts": prompts, "meta": meta}
    return res


def paper_key(name: str) -> str:
    if name.startswith("llm_generation_"):
        return "llm_generation_" + name.rsplit("_", 1)[-1]
    return name


def summarize(data):
    full = data.get("full_shot")
    full_ctx = full["meta"].get("ctx_tokens") if full else None
    out = []
    for name, d in data.items():
        rows = list(d["rows"].values())
        if not rows:
            continue
        corr = [bool(r["correct"]) for r in rows]
        em = 100 * sum(corr) / len(corr)
        lo, hi = bootstrap_ci(corr)
        ctx = d["meta"].get("ctx_tokens") or (rows and d["prompts"].get(rows[0]["idx"], {}).get("ctx_tokens"))
        s = d["setting"]
        rec = {
            "setting": name, "group": s.group if s else "", "method": s.method if s else "",
            "small_lm": (s.small_lm or "") if s else "", "target_ratio": s.ratio if s and s.ratio else "",
            "n": len(rows), "EM": round(em, 2), "EM_ci_low": round(lo, 2), "EM_ci_high": round(hi, 2),
            "ctx_tokens": ctx, "ratio": round(full_ctx / ctx, 1) if full_ctx and ctx else "",
            "gen_tokens": round(sum(r["completion_tokens"] for r in rows) / len(rows), 1),
            "prompt_tokens": round(sum(d["prompts"].get(r["idx"], {}).get("prompt_tokens", 0) for r in rows) / len(rows), 1),
            "compress_seconds": round(d["meta"].get("compress_seconds", 0.0), 2),
            "prepare_seconds": round((d["meta"].get("plan") or {}).get("prepare_seconds", 0.0), 2),
        }
        if full and name != "full_shot":
            # paired comparison on the questions both settings answered
            common = [i for i in d["rows"] if i in full["rows"]]
            a = [bool(full["rows"][i]["correct"]) for i in common]
            b = [bool(d["rows"][i]["correct"]) for i in common]
            if common:
                rec["delta_vs_full"] = round(100 * (sum(b) - sum(a)) / len(common), 2)
                rec["mcnemar_p_vs_full"] = round(mcnemar_p(a, b), 4)
        pk = PAPER.get(paper_key(name))
        if pk:
            rec["paper_EM"], rec["paper_tokens"], rec["paper_ratio"] = pk
        out.append(rec)
    return out


def md_table(recs, cols, title):
    if not recs:
        return ""
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n" for r in recs)
    return f"### {title}\n\n{head}{body}\n"


def cost_table(recs, price_in=0.002, price_out=0.002):
    """Table 7 analogue: $ to run the whole test set at GPT-3.5-Turbo-0301 prices
    ($0.002 / 1K tokens for prompt and completion)."""
    lines = ["### Inference cost for the full GSM8K test set at GPT-3.5-Turbo-0301 pricing (Table 7 analogue)\n",
             "| setting | prompt tokens / q | gen tokens / q | est. cost ($) |", "|---|---|---|---|"]
    for r in recs:
        if r["setting"] in ("full_shot", "llmlingua_5x", "llmlingua_14x", "llmlingua_20x"):
            c = 1319 * (r["prompt_tokens"] * price_in + r["gen_tokens"] * price_out) / 1000
            lines.append(f"| {r['setting']} | {r['prompt_tokens']} | {r['gen_tokens']} | {c:.2f} |")
    return "\n".join(lines) + "\n\n"


def plots(recs, data, out: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing, skipping figures")
        return
    by = {r["setting"]: r for r in recs}
    full = by.get("full_shot")

    # Figure 3: EM vs ratio per method family (default small LM only)
    fam = {
        "LLMLingua (ours)": lambda r: r["method"] == "llmlingua" and r["group"] in ("main", "curve"),
        "Selective-Context": lambda r: r["method"] == "selective_context",
        "Sentence selection": lambda r: r["setting"].startswith("sentence_selection"),
        "Random selection": lambda r: r["setting"].startswith("random_selection"),
        "LLMLingua w/ GPT-2": lambda r: r["method"] == "llmlingua" and r["small_lm"] == "gpt2",
        "LLMLingua w/ GPT-2-Alpaca": lambda r: r["method"] == "llmlingua" and r["small_lm"] == "gpt2-alpaca",
        "LLM generation": lambda r: r["method"] == "llm_generation",
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, f in fam.items():
        pts = sorted((r["ratio"], r["EM"]) for r in recs if f(r) and r["ratio"] != "")
        if pts:
            ax.plot(*zip(*pts), marker="o", label=label)
    if full:
        ax.axhline(full["EM"], ls="--", c="gray", label=f"full-shot ({full['EM']:.1f})")
    if "zero_shot" in by:
        ax.axhline(by["zero_shot"]["EM"], ls=":", c="red", label=f"zero-shot ({by['zero_shot']['EM']:.1f})")
    ax.set_xlabel("compression ratio 1/τ (GPT-3.5 tokens)")
    ax.set_ylabel("GSM8K exact match (%)")
    ax.set_title("EM vs. compression ratio (cf. paper Fig. 3)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_em_vs_ratio.png", dpi=150)
    plt.close(fig)

    # Figure 2: generated length vs ratio
    pts = sorted((r["ratio"], r["gen_tokens"]) for r in recs
                 if (r["method"] == "llmlingua" and r["group"] in ("main", "curve")) or r["setting"] == "full_shot")
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(*zip(*pts), marker="o")
        ax.set_xlabel("compression ratio 1/τ")
        ax.set_ylabel("mean generated tokens")
        ax.set_title("Generation length vs. compression (cf. paper Fig. 2)")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "fig_generation_length.png", dpi=150)
        plt.close(fig)

    # Token-level trace: what did ITPC keep?
    for name in ("llmlingua_5x", "llmlingua_20x"):
        tr = data.get(name, {}).get("meta", {}).get("trace")
        if not tr:
            continue
        losses_k = [t[2] for t in tr if t[2] is not None and t[3]]
        losses_d = [t[2] for t in tr if t[2] is not None and not t[3]]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist([losses_k, losses_d], bins=40, label=["kept", "dropped"], stacked=True)
        ax.set_xlabel("token surprisal -log p (nats) under the small LM")
        ax.set_ylabel("tokens")
        ax.set_title(f"ITPC decisions ({name})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"fig_token_trace_{name}.png", dpi=150)
        plt.close(fig)


def digit_retention(data):
    """Critical analysis: how often are digits / operators kept vs. words?"""
    lines = ["### What survives compression? (share of tokens kept, by token type)\n",
             "| setting | digits | operators (+-*/=$) | words | newline |", "|---|---|---|---|---|"]
    for name in ("llmlingua_5x", "llmlingua_14x", "llmlingua_20x"):
        tr = data.get(name, {}).get("meta", {}).get("trace")
        if not tr:
            continue
        cats = {"digits": [], "ops": [], "words": [], "nl": []}
        for comp, tok, loss, kept in tr:
            if comp != "demonstrations":
                continue
            s = tok.strip()
            if "\n" in tok:
                cats["nl"].append(kept)
            elif any(ch.isdigit() for ch in s):
                cats["digits"].append(kept)
            elif s and all(ch in "+-*/=$x×" for ch in s):
                cats["ops"].append(kept)
            elif s.isalpha():
                cats["words"].append(kept)
        f = lambda v: f"{100 * sum(v) / len(v):.0f}% (n={len(v)})" if v else "-"
        lines.append(f"| {name} | {f(cats['digits'])} | {f(cats['ops'])} | {f(cats['words'])} | {f(cats['nl'])} |")
    return "\n".join(lines) + "\n\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default="results/generations/qwen2.5-7b-instruct")
    ap.add_argument("--prompts", default="results/prompts")
    ap.add_argument("--latency", default="results/latency.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load(Path(args.gens), Path(args.prompts))
    recs = summarize(data)
    order = {s.name: i for i, s in enumerate(all_settings())}
    recs.sort(key=lambda r: order.get(r["setting"], 999))

    cols = sorted({k for r in recs for k in r}, key=lambda k: list(recs[0]).index(k) if k in recs[0] else 99)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(recs)

    show = ["setting", "n", "EM", "EM_ci_low", "EM_ci_high", "ctx_tokens", "ratio", "delta_vs_full",
            "mcnemar_p_vs_full", "paper_EM", "paper_tokens", "paper_ratio"]
    g = lambda *gs: [r for r in recs if r["group"] in gs]
    md = "# Results\n\nTarget LLM outputs from `" + args.gens + "`.\n\n"
    md += md_table(g("reference", "main", "baseline", "llm_gen"), show, "Main results (cf. paper Table 2)")
    md += md_table([r for r in recs if r["setting"] == "llmlingua_5x"] + g("ablation"), show, "Ablations at 5x (cf. paper Table 3)")
    md += md_table([r for r in recs if r["setting"] in ("llmlingua_5x", "llmlingua_14x", "llmlingua_20x")] + g("small_lm"),
                   show, "Different small LMs (cf. paper Table 5)")
    md += md_table(g("curve"), show, "Extra compression ratios (cf. paper Figure 3)")
    md += md_table(recs, ["setting", "gen_tokens", "prompt_tokens", "compress_seconds", "prepare_seconds"],
                   "Generation length and compression time")
    md += cost_table(recs)
    md += digit_retention(data)
    lat = Path(args.latency)
    if lat.exists():
        L = read_json(lat)
        md += "### Latency per request, batch size 1 (cf. paper Table 6)\n\n| setting | compression (s) | target LLM (s) | end-to-end (s) | prompt tok | gen tok |\n|---|---|---|---|---|---|\n"
        for k, v in L.items():
            md += (f"| {k} | {v['compression_seconds']:.2f} | {v['target_seconds']:.2f} | {v['end_to_end_seconds']:.2f} "
                   f"| {v['mean_prompt_tokens']:.0f} | {v['mean_completion_tokens']:.0f} |\n")
        md += "\n"
    (out / "tables.md").write_text(md, encoding="utf-8")
    plots(recs, data, out)
    print(md)


if __name__ == "__main__":
    main()
