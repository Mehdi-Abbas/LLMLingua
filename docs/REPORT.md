# Reproducing LLMLingua: Coarse-to-Fine Prompt Compression for Cost-Efficient LLM Inference

**DS5007 Natural Language Processing, Fall 2026: Class Project Report**

| | |
|---|---|
| Team | Mehdi Abbas (25K-7601), Muhammad Talha (K25-7605) |
| Paper | Jiang, Wu, Lin, Yang, Qiu. *LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models.* EMNLP 2023 (arXiv:2310.05736) |
| Official code | https://github.com/microsoft/LLMLingua |
| Our code | this repository (`llmlingua_repro/`, `scripts/`, `notebooks/LLMLingua_Colab.ipynb`) |

> **Status.** Sections 1-5 and 7 are complete.  The numbers in Section 6 come from
> `results/tables.md`, which `scripts/analyze.py` regenerates after the Colab runs.  Every
> paragraph marked **[fill after run]** must be written from those numbers, never from expectations.

---

## 1. Problem and motivation

In-context learning and chain-of-thought (CoT) prompting make prompts long: the GSM8K CoT prompt used
in the paper has 2,366 tokens before the question is even added.  Every request pays for these tokens in
latency and money, and for API-only LLMs the model itself cannot be changed.  Natural language is
redundant (Shannon, 1951), so many tokens can be removed without changing what the LLM "understands".
LLMLingua compresses the prompt with a *small* language model and sends the shorter prompt to the
black-box LLM.  The paper reports up to **20x compression with a 1.5-point drop** in GSM8K exact match.

Our goals were (i) to re-implement the method from the paper's description, (ii) to reproduce the
GSM8K results (Tables 2, 3, 5, 6, 7 and Figures 2, 3) on free hardware, and (iii) to analyse critically
when and why it works, including the proposal's question of whether it carries over to highly redundant,
unstructured text.

## 2. Method (as described in the paper)

A prompt is `x = (x_ins, x_dems, x_que)` with lengths `L_ins, L_dems, L_que` and `L` in total.  The
compression rate is `tau = L~/L` and the compression ratio is `1/tau`.

**Token information.**  For every token the small LM `M_s` gives the surprisal `-log p(x_i | x_<i)`.
High surprisal means the token is informative and is kept.

**Budget controller (Alg. 1).**
1. Demonstration rate (Eq. 2): `tau_dems = (tau*L - (tau_ins*L_ins + tau_que*L_que)) / L_dems`.
2. Rank the demonstrations by perplexity, highest first.  Keep whole demonstrations while their total
   stays within `k * tau_dems * L_dems` (`k` = granular control coefficient).
3. Give the unused budget to the instruction and question (Eq. 3):
   `delta_tau = (k*tau_dems*L_dems - L~_D) / (L_ins + L_que)`.

**Iterative token-level prompt compression, ITPC (Alg. 2).**  Split the remaining prompt into
segments of 100 tokens.  For segment `s_j`, compute surprisal **conditioned on the already-compressed
previous segments** (Eq. 5).  Find the threshold `gamma_j` that keeps the fraction `tau_{s_j}` of the
segment (Eq. 6: `tau_ins + delta_tau`, `tau_dems` or `tau_que + delta_tau` depending on the component),
and keep the tokens above it (Eq. 7).  Re-scoring against the compressed prefix fixes the
"conditional independence" error of one-pass methods such as Selective-Context (Eq. 4).

**Distribution alignment (Sec. 4.3).**  Instruction-tune `M_s` on LLM-generated data (Alpaca) so its
distribution is closer to the target LLM's (Eq. 8).

**Cost (Eq. 9).**  `c = (L + k*L/tau + L/tau) * c_small + L/tau * c_LLM`.  The first terms are the
budget controller, ITPC scoring and the KV-cached compressed prefix; the last term is the LLM call on
the compressed prompt.

## 3. Implementation

### 3.1 Code map

| paper element | implementation |
|---|---|
| `-log p` with `M_s` | `SmallLM.token_losses`, `SmallLM.sequence_ppl` (`small_lm.py`) |
| compressed prefix `s~_<j` with KV cache | `PrefixState.score` / `PrefixState.append` (`small_lm.py`) |
| Eq. 2, Alg. 1, Eq. 3 | `demo_compression_rate`, `rank_demonstrations`, `select_demonstrations`, `run_budget_controller` (`budget_controller.py`) |
| Eq. 5-7, Alg. 2 | `compress_component` (`itpc.py`) |
| Eq. 6 rate assignment, full pipeline | `LLMLingua._rates`, `LLMLingua.prepare`, `LLMLingua.compress_question` (`compressor.py`) |
| Eq. 8 | `scripts/train_alignment.py` (Alpaca recipe of App. A.2) |
| Table 3 ablations | `LLMLinguaConfig(iterative=False / use_budget_controller=False / dynamic_ratio=False / ranking="random")`, `baselines.remove_stopwords` |
| baselines of Table 2 / Fig. 3 | `baselines.py` |
| black-box LLM | `target_llm.py` (vLLM, HF, OpenAI-compatible) |

### 3.2 How ITPC is implemented efficiently

`PrefixState` holds the KV cache of the **compressed** prompt built so far, plus the logits of its last
token.  To score segment `s_j` we run the model only on the segment's original tokens on top of that
cache.  The surprisal of the first segment token comes from the stored last logits; the others come from
the segment's own logits.  The cache is then cropped back, and only the **kept** tokens are appended.
The cost is therefore exactly the `k*L/tau` (scoring) plus `L/tau` (appending) terms of Eq. 9.
A unit test (`test_prefix_scoring_matches_full_forward`) checks that cached scores equal a fresh full
forward pass to within 1e-3.

Choosing `gamma_j` as a quantile and keeping tokens above it is the same as keeping the
`round(tau_{s_j} * |s_j|)` most surprising tokens.  We do the latter and carry rounding errors over from
segment to segment, so a component lands exactly on its budget.

The "w/o ITPC" ablation uses the *same loop* but appends the original segment instead of the compressed
one, so every token is scored against an uncompressed history.  That is exactly a single-pass
estimate, and this is the only difference between the two variants.

### 3.3 Interpretations where the paper is under-specified

1. **At least one demonstration is kept.**  At 20x the coarse budget (~235 tokens) is smaller than every
   GSM8K demonstration, so a literal Alg. 1 keeps none.  The paper's own 20x prompt (Fig. 1, Fig. 4)
   contains one demonstration, so we force the top-ranked one.  With GPT-2 as the small LM, our
   controller picks the *same* demonstration as the paper's Figure 1 at 20x (the "Sam bought a dozen
   boxes" highlighter problem).
2. **`delta_tau` is clipped at 0.**  When the forced demonstration overshoots the coarse budget, Eq. 3 turns
   negative and would shrink the question's budget.  That contradicts Sec. 4.1, which says questions need
   the lowest compression.
3. **The demonstration rate absorbs the remaining global budget**:
   `tau'_D = (tau*L - tau'_ins*L_ins - tau'_que*L_que) / L~_D`.  Read literally, Eq. 6 would apply
   `tau_dems`, which is relative to *all* demonstrations, to the *selected* subset and compress about `k` times
   too much.  Our formula equals Eq. 2's budget whenever `delta_tau = 0` and guarantees the overall target.
4. **Segments never cross component boundaries** (each component has its own rate in Eq. 6).
   Separators between components are structural and never dropped.
5. **Shared prefix.**  In GSM8K the instruction and demonstrations are the same for every question and the
   budget controller does not look at the question.  We therefore compress them once and compress each
   question conditioned on the cached compressed prefix.  This is exactly what Alg. 2 computes for the
   last segment(s).  The one approximation is that Eq. 2/3 need `L_que` in advance; we use the mean
   test-question length.
6. **Budget calibration to GPT-3.5 tokens.**  The paper defines ratios in GPT-3.5 tokens, but the budget is
   enforced in small-LM tokens.  Compressed fragments re-tokenise differently: in our first runs a nominal
   5x came out at 4.7x and 20x at 18x.  For every budgeted method (ours and baselines alike) we
   rescale the budget at most twice until the context is within 3 % of the GPT-3.5 target.  This makes
   all comparisons happen at matched true ratios (`meta.calibration` records each round).
7. **Start token.**  GPT-2 and Qwen have no BOS token, so their end-of-text token serves as context so
   that the first token also gets a conditional probability.  Models with a short context (GPT-2: 1,024)
   use a sliding window.

### 3.4 Differences we found between the paper and the official code

We read the official `llmlingua` package (v0.2.2) only to cross-check details.  Our implementation follows
the **paper** and records where the two disagree, because these differences matter for a reproduction:

| aspect | paper | official code |
|---|---|---|
| instruction / question compression | rates `tau_ins = 0.85`, `tau_que = 0.9` (+`delta_tau`) | instruction and question are **not compressed** at all, only concatenated |
| demonstration selection stop rule | stop *before* exceeding `k*tau_dems*L_dems` | appends the demonstration that crosses the budget, then stops (always overshoots) |
| `k` for GSM8K | `k = 2` | the GSM8K example notebook uses `context_budget="*1.5"` |
| threshold `gamma_j` | from the PPL distribution of segment `s_j` | from the distribution of *all* tokens kept so far plus the current segment |
| per-segment rate | `tau_ins + delta_tau` / `tau_dems` / `tau_que + delta_tau` | one global rate (target / selected length) |

Because the paper compresses the question with `tau_que = 0.9` and the official code does not, we added the
setting `llmlingua_keep_question_{5,20}x` (`tau_que = 1`) to measure what this choice is worth.

### 3.5 Baselines

* **Selective-Context** (Li, 2023): self-information from one pass of the *same* small LM.  Lexical units
  are spaCy noun chunks plus the remaining words (phrase level, as in the paper), with word level as the
  fallback.  A unit's score is the sum of its tokens' self-information.  Units are kept by score until the
  budget is used up.
* **Sentence Selection / Random Selection**: whole sentences (CoT lines) ranked by perplexity, or randomly.
* **1-shot / zero-shot**: first demonstration only / instruction only.
* **LLM generation**: the paper asked GPT-4, using the ten instructions of Appendix C (included verbatim in
  `baselines.LLM_GENERATION_INSTRUCTIONS`).  We have no GPT-4 budget, so the *target* LLM rewrites the
  prompt with instructions #4 and #7.  This is a weaker stand-in and is labelled as such.
* **Remove stop words**: NLTK's English list (vendored).

## 4. Experimental setup

* **Data.** GSM8K test set, all 1,319 questions (`openai/gsm8k`).
* **Prompt.** Instruction `"Follow the given examples and answer the question."`, then the 8-shot complex
  CoT prompt of Fu et al. (2023b), then `"Question: <q>\nLet's think step by step"`.  The CoT prompt is the
  same file the paper uses, verified at 2,366 GPT-3.5 tokens (= Table 2, "Full-shot").
* **Target LLM.** `Qwen2.5-7B-Instruct` (4-bit AWQ) served by vLLM on a free Colab T4, chat template,
  greedy decoding, 400 new tokens max.  GPT-3.5-Turbo-0301 has been retired and an API would cost money.
  The `openai` backend runs the identical pipeline against any API.
* **Small LMs.**
  * Default: `Llama-2-7B-chat`, the official repo's default; an instruction-tuned 7B, like the paper's
    Alpaca-7B.
  * "w/o alignment": `Llama-2-7B` base.
  * Table 5: GPT-2 small and our GPT-2-Alpaca.
  * Alignment study with the target's own family: `Qwen2.5-0.5B` vs `Qwen2.5-0.5B-Instruct`.
* **Hyper-parameters.** `k = 2`, `tau_ins = 0.85`, `tau_que = 0.9`, segment size 100 (paper Sec. 5.1).
* **Constraints.** 5x / 14x / 20x, the paper's "1-shot / half-shot / quarter-shot" rows, measured
  on instruction + demonstrations in GPT-3.5 tokens (the paper's convention).  Figure 3 adds 2x, 3x, 10x,
  25x and 30x.
* **Metric.** Exact match of the final number, plus a 95 % bootstrap CI and an exact McNemar test against
  full-shot on the same questions.
* **Compute.** One free Colab T4 (16 GB).  The small LM and target are run in separate stages because two
  7B models do not fit together.

## 5. Sanity checks before the main runs (local CPU, GPT-2 as small LM)

* 26 unit tests pass (`python -m pytest tests`): KV-cache correctness, Eq. 2, the selection rule, rate
  accuracy, all ablations, baselines' budgets, answer extraction.
* After calibration, achieved ratios on GSM8K: 5.0x (target 5), 19.6x (20), 13.9x (14).
  Selective-Context reached 20.3x and sentence selection 13.9x.
* The 20x prompt selected the same demonstration as the paper's Fig. 1, and it reads very similarly, e.g.
  `Sam bought dozen boxes, 30 highl pens inside box rearr five packages six high sold per high separately ...`.
* End-to-end smoke test with a 0.5B target on CPU (2 questions): pipeline, extraction and scoring work.

## 6. Results

The tables come from `scripts/analyze.py` (`results/tables.md`).  The paper's numbers (GPT-3.5-Turbo
target) appear next to ours.  All rows use the full GSM8K test set (n = 1,319) unless marked otherwise.
Target: Qwen2.5-7B-Instruct (AWQ, greedy).  Small LM: Llama-2-7B-chat.  Full tables, with every
setting: `results/analysis/tables.md` and `results/analysis/summary.csv`.

### 6.1 Main results (Table 2)

"Tokens" is the compressed instruction + demonstrations in GPT-3.5 tokens, without the question (the
paper's convention).  Δ and McNemar p are against our full-shot run on the same questions.

| setting | paper EM | paper tokens | our EM [95 % CI] | our tokens | ratio | Δ vs full | McNemar p |
|---|---|---|---|---|---|---|---|
| Full-shot | 78.85 | 2,366 | 82.26 [80.2, 84.3] | 2,374 | 1x | – | – |
| 1-shot | 77.10 | 422 | 79.38 [77.2, 81.5] | 431 | 5.5x | −2.88 | 0.004 |
| Zero-shot | 48.75 | 11 | 77.03 [74.7, 79.2] | 9 | 264x | −5.23 | <0.001 |
| LLMLingua 5x | 79.08 | 446 | 77.48 [75.3, 79.7] | 480 | 4.9x | −4.78 | <0.001 |
| LLMLingua 14x | 77.41 | 171 | 78.70 [76.5, 80.8] | 166 | 14.3x | −3.56 | <0.001 |
| LLMLingua 20x | 77.33 | 117 | 68.54 [66.2, 71.0] | 121 | 19.6x | −13.72 | <0.001 |
| LLMLingua 20x, question kept (official-code behaviour) | – | – | 78.85 [76.7, 80.9] | 118 | 20.1x | −3.41 | <0.001 |
| Selective-Context 5x | 53.98 (452 tok) | | 78.47 [76.4, 80.7] | 463 | 5.1x | −3.79 | <0.001 |
| Selective-Context 14x | 52.99 (218 tok, 11x) | | 78.01 [75.8, 80.1] | 167 | 14.2x | −4.25 | <0.001 |
| Selective-Context 20x | 44.20 (157 tok, 15x) | | 76.12 [73.9, 78.5] | 120 | 19.8x | −6.14 | <0.001 |
| Sentence Selection 5x | – | | 83.09 [81.2, 85.1] | 480 | 4.9x | +0.83 | 0.42 |
| Sentence Selection 14x | 72.33 (230 tok, 10x) | | 83.40 [81.4, 85.3] | 167 | 14.2x | +1.14 | 0.26 |
| Sentence Selection 20x | 66.67 (195 tok, 12x) | | 84.15 [82.1, 86.0] | 121 | 19.6x | +1.90 | 0.054 |
| Random Selection 5x | – | | 79.76 [77.5, 81.9] | 476 | 5.0x | −2.50 | 0.010 |
| Random Selection 14x | – | | 78.17 [76.0, 80.2] | 168 | 14.1x | −4.09 | <0.001 |
| Random Selection 20x | – | | 79.08 [76.8, 81.1] | 129 | 18.4x | −3.18 | 0.002 |
| LLM generation 5x / 20x | 71.87 / 56.33 (GPT-4) | | not run yet | | | | |

Random Selection keeps randomly chosen whole sentences.  At 20x it reached only 18.4x: whole sentences
are too coarse to hit the budget exactly.

Our baselines run at exactly the same ratios as LLMLingua (5 / 14 / 20x).  The paper ran its baselines
at lower ratios (e.g. Selective-Context at 5 / 11 / 15x), which favoured them.

**What the rows say.**

* **Absolute scores are higher than the paper's.**  Qwen2.5-7B-Instruct beats GPT-3.5-Turbo-0301 on
  GSM8K, so full-shot is 82.3 against 78.9.  The comparison that matters is each row against our own
  full-shot.
* **Zero-shot is the big difference.**  The paper's GPT-3.5 drops to 48.8 without demonstrations.  Our
  target still scores 77.0.  So the eight demonstrations are worth only about 5 points to this model,
  and every compression method lands between 77 and 84.
* **LLMLingua at 5x and 14x does not reach full-shot.**  It loses 3.6–4.8 points (p < 0.001).  The
  paper's "no loss" result at these ratios does not carry over.  At 5x and 14x LLMLingua is no better
  than dropping the demonstrations altogether (zero-shot 77.0).
* **LLMLingua at 20x collapses to 68.5**, below zero-shot.  The main new thing at 20x is that the question
  also gets compressed (Section 7, point 7).  With the question kept and the same demonstration size,
  20x scores 78.9.  The paper's 77.3 lies within that row's confidence interval.
* **Sentence Selection is the best method in our setup.**  It keeps whole sentences of the selected
  demonstrations and is statistically indistinguishable from full-shot at all three ratios (p ≥ 0.05).
  This reverses the paper's ranking.
* **Selective-Context does far better than the paper reports** (76–78 against 44–54).  Like Sentence
  Selection, it leaves the question alone, and our target barely needs the demonstrations it damages.
* **LLMLingua does not beat random sentences.**  Head-to-head on the same questions (McNemar):
  * At 5x, LLMLingua 77.5 against Random Selection 79.8 (p = 0.015).
  * At 14x, 78.7 against 78.2 (p = 0.67).
  * At 20x with the question kept, 78.8 against 79.1 (p = 0.87).
  * Against zero-shot, LLMLingua 5x is 77.5 against 77.0 (p = 0.66).  The compressed demonstrations
    add nothing measurable for this target.

### 6.2 Ablations at 5x (Table 3)

Paper: Ours 79.08; w/o ITPC 72.93; w/o budget controller 73.62; w/o dynamic ratio 77.26;
random selection 72.78; w/o alignment 78.62; remove stop words 76.27 (1.3x).

All rows: n = 1,319.  "p vs ours" is McNemar against LLMLingua 5x on the same questions.

| setting | paper EM | our EM [95 % CI] | ratio | Δ vs ours | p vs ours | question keep rate |
|---|---|---|---|---|---|---|
| LLMLingua 5x (ours) | 79.08 | 77.48 [75.3, 79.7] | 4.9x | – | – | 1.0 |
| w/o ITPC | 72.93 | 79.61 [77.4, 81.7] | 4.9x | +2.13 | 0.004 | 1.0 |
| w/o budget controller | 73.62 | **2.12** [1.4, 3.0] | 5.0x | −75.4 | <0.001 | **0.175** |
| w/o dynamic compression ratio | 77.26 | **54.74** [52.1, 57.3] | 5.0x | −22.7 | <0.001 | **0.755** |
| random selection in budget controller | 72.78 | 78.77 [76.6, 80.9] | 5.0x | +1.29 | 0.13 | 1.0 |
| w/o distribution alignment (Llama-2-7B base) | 78.62 | 77.33 [75.1, 79.5] | 5.0x | −0.15 | 0.90 | 1.0 |
| remove stop words | 76.27 (1.3x) | 79.83 [77.6, 81.9] | 1.3x | – | – | not compressed |
| question kept (official-code behaviour) | – | 77.79 [75.5, 80.0] | 4.9x | +0.31 | – | 1.0 |
| w/o budget controller, question kept | 73.62 | **[fill after run]** | | | | 1.0 |
| w/o dynamic compression ratio, question kept | 77.26 | **[fill after run]** | | | | 1.0 |

**What the ablations say.**

* **ITPC.**  Without it, we score 2.1 points *higher* (p = 0.004).  The paper reports ITPC as its
  largest single gain (+6.2).  For our target, conditioning on the compressed prefix does not help.
* **Perplexity ranking in the budget controller.**  Random ranking is 1.3 points higher (p = 0.13, not
  significant).  The paper reports +6.3 for perplexity ranking.
* **Distribution alignment.**  Chat model against base model: 77.5 against 77.3 (p = 0.90).  No effect,
  like the paper's small +0.5.
* **The two collapses.**  "w/o budget controller" and "w/o dynamic ratio" collapse for a reason that has
  nothing to do with the demonstrations.  Both use one rate for every component, as the paper's
  ablation is described, so the *question* is compressed at that rate too.
  * At rate 0.175, 82 % of each question is deleted.  The model receives fragments like
    `Question Jan� du e for b m with. remainder daily fresh in dollars` and usually answers some other
    problem.
  * At rate 0.755, about a quarter of each question is deleted, which costs 23 points.
  * The paper's 73.62 and 77.26 are not possible under this reading with any LLM.  So the paper's
    ablations probably kept the question uncompressed, as its official code does.  We discuss this in
    Section 7, point 8.
  * To test this, the last two rows rerun both ablations with `keep_question=True`: one rate for the
    instruction and demonstrations, and the question left whole.

Taken together, none of LLMLingua's components measurably helps this target at 5x.  The only component
that matters is how much of the question survives.

### 6.3 EM against compression ratio (Figure 3)

![EM vs ratio](../results/analysis/fig_em_vs_ratio.png)

The extra ratios (2, 3, 10, 25, 30x) use the first 500 test questions to save GPU time.  On those 500,
full-shot scores 83.4, not 82.3, so compare these points with 83.4.  With n = 500 the 95 % CI is about
±3.5 points.

| ratio | LLMLingua | Selective-Context | Sentence Selection | LLMLingua question keep rate | selected demonstrations |
|---|---|---|---|---|---|
| 2x | 80.4 | – | – | 1.0 | 7 of 8 |
| 3x | 81.2 | – | – | 1.0 | 4 |
| 10x | 83.2 | 76.0 | 84.8 | 1.0 | 1 (#6) |
| 25x | 72.0 | 78.4 | 85.8 | 0.9 | 1 (#6) |
| 30x | 73.6 | 78.6 | 82.4 | 0.9 | 1 (#6) |

* **LLMLingua's curve is not monotonic.**  Its best point is 10x (83.2, equal to full-shot).  At 10x the
  budget controller keeps one demonstration and the token-level step removes only 16 % of it.
  At 2x, 3x and 5x it keeps more demonstrations but cuts 24–48 % of their tokens, and it scores lower.
  For this target, *one intact demonstration beats many damaged ones*.
* **From 20x on, the question is compressed** (keep rate 0.9) and LLMLingua falls to 69–74.
* **Sentence Selection stays at or above full-shot up to 30x.**
* **Selective-Context stays flat at 76–79**, close to zero-shot.

### 6.4 Small LMs (Table 5), latency (Table 6), cost (Table 7)

The small-LM prompts (GPT-2, Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct) are built, but the target LLM has not
run on them yet.  The GPU quota ran out.  **[fill after run]**  The cost table (Table 7 analogue) is
in `results/analysis/tables.md`: at GPT-3.5-Turbo-0301 prices, full-shot costs $7.14 for the test set,
and LLMLingua costs $2.16 at 5x and $1.19 at 20x.

## 7. Critical analysis

Each point below is a question we test with the data, not a conclusion decided in advance.
**[fill after run]** marks where the measured answer goes.

1. **Is "compressed beats full-shot" real?**  The paper's 5x result (79.08 vs 78.85) is a gap of 0.23
   points, about 3 of 1,319 questions.  We report McNemar p-values; a gap of this size is expected to be
   within noise.  The fair claim is "no measurable loss", which is still impressive.
   *Measured:* we do not see "no loss" either.  LLMLingua 5x is 4.8 points below full-shot (77.5 vs
   82.3, McNemar p < 0.001), and 14x is 3.6 points below.  Sentence Selection does show no measurable
   loss (+0.8 to +1.9, p = 0.42 / 0.26 / 0.054).  Its slight gains over full-shot are not significant
   either, so they should not be read as "compression helps".
2. **Do demonstrations still matter for a 2026 model?**  Modern instruction-tuned models have seen
   GSM8K-style data in training.  If zero-shot is close to full-shot, then *any* compression looks
   lossless and GSM8K stops being a good test of whether reasoning information is preserved.  The
   zero-shot / 1-shot / random-selection rows tell us how much headroom compression actually has.
   *Measured:* zero-shot scores 77.0, against 48.8 in the paper.  The demonstrations are worth about
   5 points to our target, against 30 for GPT-3.5-Turbo-0301.  So on GSM8K with a modern model, a
   compression method can lose most of the demonstrations' content and still score in the high 70s.  The
   benchmark can tell 77 from 82, but it can no longer show the paper's large gaps between methods.
   This is the main limitation of our reproduction, and a general warning about reusing 2023
   benchmarks.
3. **What does the compressed prompt preserve?**  `analyze.py` reports the share of digits, operators and
   words kept.  Perplexity-based dropping keeps rare tokens (numbers), but breaks them apart
   ("36030lters" in the paper's Fig. 1).  Does the LLM rely on the reasoning *structure* or on the numbers?
   *Measured:* LLMLingua does not keep numbers preferentially.  Share of tokens kept in the demonstrations:

   | ratio | digits | operators | words |
   |---|---|---|---|
   | 5x | 59 % | 80 % | 80 % |
   | 14x | 45 % | 49 % | 62 % |
   | 20x | 31 % | 37 % | 47 % |

   Digits are cut more often than words, probably because many digit tokens (the trailing `000` of
   `80,000`, for example) are easy for the small LM to predict.  Sentence
   Selection keeps fewer demonstrations but leaves each kept sentence whole, and it scores best.  For
   this target, intact reasoning steps are worth more than token-level coverage of many demonstrations.
4. **Tokenizer mismatch** (the paper's own limitation).  We measured it directly: before calibration a
   nominal 5x was 4.7x and 20x was 18x in GPT-3.5 tokens.  Fragments re-tokenise into more tokens than
   fluent text, so budgets must be calibrated against the target tokenizer.
5. **When does compression save compute?**  Eq. 9 assumes `c_small ≈ c_LLM / 25` (7B vs 175B).  In our
   setup the small LM (7B) is as large as the target (7B), so stage I+II costs about as much per token as
   the target call it saves.  The savings come only from a much smaller compressor: compare
   GPT-2 / Qwen-0.5B (Table 5 analogue) and the latency study.  **[fill after run]**
6. **Shorter outputs?**  The paper reports that compressed prompts lead to shorter generations
   (Fig. 2).  For a chat model that ignores the demonstrations' style this may not hold.
   *Measured:* it does not hold.  Mean generation length is 265 tokens for full-shot and 264–270 for
   LLMLingua at every ratio (zero-shot: 276).  The model writes its own chain-of-thought length whatever
   the prompt.  Only Sentence Selection gives slightly shorter answers (239–250 tokens).
7. **Paper vs official code.**  The `keep_question` variant shows whether compressing the question
   (`tau_que = 0.9`, paper) or not (official code) matters.
   *Measured:* it matters a great deal, but only at 20x.
   * **Why only at 20x.**  At 5x and 14x, the demonstrations chosen by the budget controller use less than
     their budget.  Eq. 3 hands the spare budget to the instruction and question, which lifts their keep
     rate to 1.0 (`rate_que = 1.0` in the saved plans), so the question is never compressed.  At 20x the
     single selected demonstration (#6) already uses more than its budget.  Then Δτ = 0, and the question
     is compressed at the base rate of 0.9.  The same happens at 25x and 30x.
   * **What 10 % costs.**  Dropping 10 % of the question tokens costs 10.3 points (68.5 vs 78.9, at the
     same demonstration size).
   * **Why it costs so much.**  The dropped tokens are often parts of numbers.  An example:
     `He buys a house for $80,000 and then puts in $50,000 in repairs` became
     `He bu a house for $80,00 and then puts in $50,0 in rep`.  A number changed in 182 of the 1,319
     questions (13.8 %).  On those questions EM is 40.1 with the compressed question, against 68.7 with
     the question kept.  On the other 1,137 it is 73.1 against 80.5: word fragments such as "bu" and
     "fli" hurt as well.
   * **Conclusion.**  The official code does not compress the question, which avoids this failure.  Our
     data supports that choice over the paper's Algorithm 1.  The extra small-LM pass over every
     question also costs time: 325 s for the 1,319 questions at 20x, against 8 s when the question is
     kept.
8. **What the paper's ablations actually removed.**  Section 5.3 describes "w/o budget controller" and
   "w/o dynamic compression ratio" as one compression rate for all components.  We implemented exactly
   that and got 2.1 and 54.7 EM (Section 6.2).  The question is deleted at 82 % and 25 %.  No LLM can
   answer a question it never sees, so the paper's 73.6 and 77.3 must come from runs that kept the
   question whole.  That matches the official code, which never compresses the question.  The paper's
   Table 3 therefore compares the components on the demonstrations only.  Our Table 3 is not directly
   comparable on these two rows, and we flag them rather than report them as a reproduction failure.
9. **Token-level against unit-level compression.**  The cleanest pattern across all our runs is that
   cutting tokens inside a demonstration hurts, and keeping whole units helps:
   * Sentence Selection matches or beats full-shot from 5x to 30x.
   * LLMLingua is at its best (10x) when it cuts fewest tokens from the one demonstration it keeps.
   * Turning off ITPC (each token scored against the uncompressed text, same budget) helps slightly.
   * Random whole sentences do as well as LLMLingua.

   The paper's GPT-3.5 needed the demonstrations (zero-shot 48.8) and could apparently read through
   fragments.  Our target barely needs them, but fragments seem to distract it.  A cheap sentence-level
   selector is the better compressor for this kind of target.

## 8. Extension: compressing redundant, unstructured text (server logs)

**Benchmark** (`synthetic_logs.py`): 100 HDFS-style logs of 60 lines (~3k GPT-3.5 tokens) built from the
LogHub HDFS templates.  Each log hides three anomalies (checksum error, serving exception, disk nearly
full), and one question asks for an exact value (block id, offset, IP, disk, percentage).  We measure
*retention* (does the answer string survive compression verbatim; target-free) and target-LLM QA
accuracy.  Log blocks of 5 lines play the role of demonstrations.

**Hypothesis under test.**  Logs are the ideal case for "low perplexity = redundant", since the template
words are highly predictable.  They are also the worst case for "high perplexity = important", since every
line carries random IDs and IPs that are surprising *and* irrelevant.  LLMLingua does not look at the
question, so it cannot tell the one important random number from the hundred unimportant ones.

**Our extension.**  `ranking="question"` ranks blocks by how well they predict the question (mean surprisal
of the question conditioned on the block), in the spirit of the follow-up LongLLMLingua.

**Results** **[fill after run]**: `results/logs_table.md` (retention can be computed on a CPU;
QA accuracy needs the target).

## 9. Reproducibility

* Seeds are fixed (random baselines, subsets).  Decoding is greedy.  Every setting's metadata (budgets,
  calibration rounds, selected demonstrations, per-component rates, token trace, timings) is stored in
  `results/prompts/<setting>.meta.json`.
* Exact commands: see `notebooks/LLMLingua_Colab.ipynb` or README Section 3.

## References

* Jiang et al. 2023. LLMLingua. EMNLP.  ·  Jiang et al. 2024. LongLLMLingua. ACL.
* Li 2023. Selective-Context (arXiv:2304.12102).  ·  Cobbe et al. 2021. GSM8K.
* Fu et al. 2023. Complexity-based prompting; chain-of-thought-hub.  ·  Taori et al. 2023. Alpaca.
* Zhu et al. 2023. LogHub.  ·  Shannon 1951. Prediction and entropy of printed English.
