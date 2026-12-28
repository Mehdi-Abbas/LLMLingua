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

* 23 unit tests pass (`python -m pytest tests`): KV-cache correctness, Eq. 2, the selection rule, rate
  accuracy, all ablations, baselines' budgets, answer extraction.
* After calibration, achieved ratios on GSM8K: 5.0x (target 5), 19.6x (20), 13.9x (14).
  Selective-Context reached 20.3x and sentence selection 13.9x.
* The 20x prompt selected the same demonstration as the paper's Fig. 1, and it reads very similarly, e.g.
  `Sam bought dozen boxes, 30 highl pens inside box rearr five packages six high sold per high separately ...`.
* End-to-end smoke test with a 0.5B target on CPU (2 questions): pipeline, extraction and scoring work.

## 6. Results  **[fill after run]**

Copy the tables from `results/tables.md` here.  The paper's numbers (GPT-3.5-Turbo target) appear
next to ours in every table.

### 6.1 Main results (Table 2)

| setting | paper EM | paper tokens | our EM [95 % CI] | our tokens | ratio | Δ vs full | McNemar p |
|---|---|---|---|---|---|---|---|
| Full-shot | 78.85 | 2,366 | | | 1x | – | – |
| 1-shot | 77.10 | 422 | | | | | |
| Zero-shot | 48.75 | 11 | | | | | |
| LLMLingua 5x | 79.08 | 446 | | | | | |
| LLMLingua 14x | 77.41 | 171 | | | | | |
| LLMLingua 20x | 77.33 | 117 | | | | | |
| Selective-Context 5x / 14x / 20x | 53.98 / 52.99 / 44.20 | | | | | | |
| Sentence Selection 14x / 20x | 72.33 / 66.67 | | | | | | |
| LLM generation 5x / 20x | 71.87 / 56.33 (GPT-4) | | | | | | |

### 6.2 Ablations at 5x (Table 3)

Paper: Ours 79.08; w/o ITPC 72.93; w/o budget controller 73.62; w/o dynamic ratio 77.26;
random selection 72.78; w/o alignment 78.62; remove stop words 76.27 (1.3x).

### 6.3 Small LMs (Table 5), latency (Table 6), cost (Table 7), Figures 2 and 3

Generated by `scripts/analyze.py` and `scripts/latency.py`.

## 7. Critical analysis

Each point below is a question we test with the data, not a conclusion decided in advance.
**[fill after run]** marks where the measured answer goes.

1. **Is "compressed beats full-shot" real?**  The paper's 5x result (79.08 vs 78.85) is a gap of 0.23
   points, about 3 of 1,319 questions.  We report McNemar p-values; a gap of this size is expected to be
   within noise.  The fair claim is "no measurable loss", which is still impressive.  **[fill after run]**
2. **Do demonstrations still matter for a 2026 model?**  Modern instruction-tuned models have seen
   GSM8K-style data in training.  If zero-shot is close to full-shot, then *any* compression looks
   lossless and GSM8K stops being a good test of whether reasoning information is preserved.  The
   zero-shot / 1-shot / random-selection rows tell us how much headroom compression actually has.
   **[fill after run]**
3. **What does the compressed prompt preserve?**  `analyze.py` reports the share of digits, operators and
   words kept.  Perplexity-based dropping keeps rare tokens (numbers), but breaks them apart
   ("36030lters" in the paper's Fig. 1).  Does the LLM rely on the reasoning *structure* or on the numbers?
   **[fill after run]**
4. **Tokenizer mismatch** (the paper's own limitation).  We measured it directly: before calibration a
   nominal 5x was 4.7x and 20x was 18x in GPT-3.5 tokens.  Fragments re-tokenise into more tokens than
   fluent text, so budgets must be calibrated against the target tokenizer.
5. **When does compression save compute?**  Eq. 9 assumes `c_small ≈ c_LLM / 25` (7B vs 175B).  In our
   setup the small LM (7B) is as large as the target (7B), so stage I+II costs about as much per token as
   the target call it saves.  The savings come only from a much smaller compressor: compare
   GPT-2 / Qwen-0.5B (Table 5 analogue) and the latency study.  **[fill after run]**
6. **Shorter outputs?**  The paper reports that compressed prompts lead to shorter generations
   (Fig. 2).  For a chat model that ignores the demonstrations' style this may not hold.  **[fill after run]**
7. **Paper vs official code.**  The `keep_question` variant shows whether compressing the question
   (`tau_que = 0.9`, paper) or not (official code) matters.  **[fill after run]**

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
