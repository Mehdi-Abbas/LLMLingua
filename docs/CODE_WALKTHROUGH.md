# Code walk-through

This guide explains how the code is organised, follows one prompt through the compressor line by line,
and shows how every table and figure of the report is produced.  The project report with all results is
[`REPORT.md`](REPORT.md); the setup and the paper comparison are in the [README](../README.md).

Repository: <https://github.com/Mehdi-Abbas/LLMLingua>

---

## 1. Install and check (5 minutes, any laptop)

```bash
git clone https://github.com/Mehdi-Abbas/LLMLingua.git
cd LLMLingua
pip install -r requirements.txt        # torch, transformers, datasets, tiktoken, ... (vLLM only needed on a GPU)
python -m pytest tests -q              # 26 tests, about 4 minutes on a CPU
python scripts/demo.py                 # compress one GSM8K prompt 20x with GPT-2 and print each stage
```

`requirements.txt` lists every dependency: the core ones for compression, and optional ones (`vllm`,
`bitsandbytes`, `spacy`) for the GPU experiments.  The Colab notebook installs everything itself.

`scripts/demo.py` prints what each stage decided, for example at 20x:

```
stage I - budget controller (Algorithm 1)
  demonstrations ranked by perplexity: [6, 4, 7, 1, 3, 0, 2, 5]
  coarse budget k*tau_dems*L_dems = 217 tokens -> kept demonstrations [6]
  delta_tau (Eq. 3) = 0.000
  rates: instruction 0.85, demonstrations 0.44, question 0.90

stage II - iterative token-level compression (Algorithm 2), result:
  Follow the given examples and answer question.  Question Sam bought dozen boxes, 30 highl pens
  inside box rearr five these packages six high sold3 per high separately ...
  Question: Josh decides to try flipping a house. He buys a house for $80, and then puts in $50 ...
```

The kept demonstration is the same "Sam bought a dozen boxes" example as in the paper's Figure 1.  The
last line shows the problem we found: at 20x the question is compressed too, and `$80,000` becomes `$80,`.
`python scripts/demo.py --keep-question` shows the fix.

---

## 2. The big picture

LLMLingua shortens a prompt *before* it is sent to a large "target" model.  A small language model
scores how surprising each token is; predictable tokens are dropped.

```
 prompt = instruction + 8 demonstrations + question
            |
            v
 [small LM]  llmlingua_repro/small_lm.py          token surprisal -log p, with a KV cache
            |
            v
 Stage I   budget_controller.py  (Algorithm 1)    keep whole demonstrations, give each part a rate
            |
            v
 Stage II  itpc.py  (Algorithm 2)                 drop low-surprisal tokens, 100-token segments,
            |                                     each scored against the already-compressed text
            v
 compressed prompt  --->  target LLM  (target_llm.py: vLLM / Hugging Face / OpenAI API)
                                |
                                v
                          answer -> gsm8k.py extracts the final number -> exact match
```

`compressor.py` ties stages I and II together into the `LLMLingua` class.  Everything else either feeds
it (data, settings) or evaluates its output (inference, analysis).

---

## 3. Where everything is

| folder / file | what it does |
|---|---|
| **`llmlingua_repro/`** | **the library: our re-implementation of the paper** |
| `small_lm.py` | `SmallLM` wraps any Hugging Face causal LM: token surprisal, perplexity, and `PrefixState`, the KV cache of the compressed prompt used by ITPC |
| `budget_controller.py` | Algorithm 1: Eq. 2 (demonstration rate), ranking by perplexity, selection under the coarse budget, Eq. 3 (`delta_tau`) |
| `itpc.py` | Algorithm 2: `compress_component` compresses one part of the prompt segment by segment (Eq. 5–7) |
| `compressor.py` | `LLMLingua` and `LLMLinguaConfig`: runs stage I then stage II, assigns the per-part rates (Eq. 6), and has a switch for every ablation of Table 3 |
| `baselines.py` | Selective-Context, Sentence Selection, Random Selection, random tokens, k-shot, stop-word removal, the LLM-generation instructions |
| `gsm8k.py` | loads GSM8K and the paper's 8 demonstrations, formats the question, extracts the answer number, exact match |
| `target_llm.py` | the black-box target LLM: vLLM (Colab), Hugging Face `generate`, or any OpenAI-compatible API |
| `experiments.py` | registry of all ~60 experimental settings, and `build_prompts`, which turns a setting into one prompt per question |
| `synthetic_logs.py` | the server-log benchmark for our extension |
| `utils.py` | GPT-3.5 token counting (`tiktoken`), budget calibration, JSONL helpers |
| **`scripts/`** | **command-line steps of the experiments** |
| `compress.py` | step 1: build the compressed prompts of each setting (`results/prompts/`) |
| `infer.py` | step 2: send them to the target LLM and score exact match (`results/generations/`) |
| `analyze.py` | step 3: tables next to the paper's numbers, confidence intervals, McNemar tests, figures (`results/analysis/`) |
| `latency.py` | Table 6: latency with batch size 1 |
| `llm_generation_baseline.py` | the "GPT4-Generation" baseline, with the target LLM doing the rewrite |
| `train_alignment.py` | distribution alignment: instruction-tunes GPT-2 on Alpaca (GPT-2-Alpaca) |
| `log_experiment.py` | the extension: compressing server logs |
| `demo.py` | the one-prompt demo above |
| `notebooks/LLMLingua_Colab.ipynb` | runs the whole study on a free Colab T4, stage by stage, resumable |
| `tests/test_llmlingua.py` | 26 unit tests with GPT-2 on CPU |
| `data/gsm8k_prompt_hardest.txt` | the paper's 8-shot chain-of-thought prompt (2,366 GPT-3.5 tokens) |
| `results/analysis/` | our final tables (`tables.md`, `summary.csv`) and figures |

---

## 4. Following one prompt through the code

The entry point is `LLMLingua.compress()` (`llmlingua_repro/compressor.py:266`).  It calls `prepare()`
for the part shared by all questions, then `compress_question()` for the question.

### Step 1: score tokens with the small LM (`small_lm.py`)

* `SmallLM.token_losses()` (`small_lm.py:173`) returns the surprisal `-log p(x_i | x_<i)` of every token
  in one forward pass.  Long texts use a sliding window.
* `SmallLM.sequence_ppl()` (`small_lm.py:205`) turns that into a perplexity; stage I uses it to rank
  demonstrations.
* `PrefixState` (`small_lm.py:223`) keeps the KV cache of the **compressed** text so far.
  `PrefixState.score()` (`small_lm.py:278`) scores a new segment on top of it, which is Eq. 5 of the
  paper.  The cache is rolled back afterwards, and `append()` adds only the tokens that were kept.  A
  unit test checks that these cached scores equal a fresh forward pass.

### Step 2: budget controller, Algorithm 1 (`budget_controller.py`)

Called from `LLMLingua._rates()` (`compressor.py:143`).  `run_budget_controller()`
(`budget_controller.py:149`) does the whole algorithm:

1. `demo_compression_rate()`: Eq. 2, `tau_dems = (tau*L - (tau_ins*L_ins + tau_que*L_que)) / L_dems`.
2. `rank_demonstrations()`: sort the 8 demonstrations by perplexity, highest first (or randomly for the
   ablation, or by relevance to the question for our log extension).
3. `select_demonstrations()`: keep whole demonstrations while they fit in the coarse budget
   `k * tau_dems * L_dems` (with `k = 2`).
4. Eq. 3: hand the unused budget to the instruction and question, `delta_tau`, clipped at 0.

Back in `_rates()`, each part gets its rate (Eq. 6): instruction `0.85 + delta_tau`, question
`0.9 + delta_tau` (or `1.0` with `keep_question=True`), and the demonstrations take whatever remains of
the overall budget.

### Step 3: iterative token-level compression, Algorithm 2 (`itpc.py`)

`LLMLingua.prepare()` (`compressor.py:190`) calls `compress_component()` (`itpc.py:53`) for the
instruction and then the selected demonstrations.  For each 100-token segment it:

1. works out how many tokens to keep so the part ends exactly on its rate (`itpc.py:94`);
2. scores the segment against the compressed prefix with `state.score()` (`itpc.py:104`, Eq. 5);
3. keeps the most surprising tokens, which is the same as keeping tokens above the threshold `gamma_j`
   (`itpc.py:106`, Eq. 6–7);
4. appends the kept tokens to the prefix, so the next segment is scored against the *compressed* text
   (`itpc.py:112`).  The "w/o ITPC" ablation appends the original segment instead; that one line is the
   only difference.

### Step 4: the question (`compressor.py:243`)

`compress_question()` compresses the question the same way, on a copy of the cached prefix, so the
instruction and demonstrations are compressed **once** and reused for all 1,319 questions.  If the
question's rate is 1.0 it is copied unchanged and the model is not called.  The result is a
`CompressionResult` with the final prompt and token counts.

### The ablations (Table 3)

All are switches on `LLMLinguaConfig` (`compressor.py:55`), so they share every other line of code:

| ablation | switch |
|---|---|
| w/o ITPC | `iterative=False` |
| w/o budget controller | `use_budget_controller=False` |
| w/o dynamic compression ratio | `dynamic_ratio=False` |
| random selection in the budget controller | `ranking="random"` |
| question never compressed (official-code behaviour) | `keep_question=True` |
| question-aware ranking (our log extension) | `ranking="question"` |

---

## 5. The experiment pipeline

Each experimental setting (for example `llmlingua_20x`, `selective_context_5x`,
`llmlingua_no_itpc_5x`) is defined once in `all_settings()` (`experiments.py:68`).  Three scripts then
run it, each saving to disk and skipping finished work, so a Colab disconnect only costs minutes:

```
scripts/compress.py --groups main        ->  results/prompts/<setting>.jsonl       one prompt per question
                                             results/prompts/<setting>.meta.json   rates, kept demos, timings
scripts/infer.py --settings ...          ->  results/generations/<target>/<setting>.jsonl   answer, correct?
scripts/analyze.py                       ->  results/analysis/tables.md, summary.csv, fig_*.png
```

* **`compress.py`** loads GSM8K and the small LM, and calls `build_prompts()` (`experiments.py:129`)
  for each setting.  `build_prompts` also **calibrates** the budget (`utils.calibrate_budget`): the
  paper measures ratios in GPT-3.5 tokens but the small LM has its own tokenizer, so the budget is
  rescaled until the result is within 3 % of the target ratio.  All methods get this treatment, so they
  are compared at the same true ratio.
* **`infer.py`** sends every prompt to the target LLM (Qwen2.5-7B-Instruct on vLLM), extracts the final
  number (`gsm8k.extract_answer`) and checks it against the gold answer.  It saves every 256 questions.
* **`analyze.py`** computes exact match with a 95 % bootstrap confidence interval, an exact McNemar test
  against full-shot on the same questions, the paper's numbers alongside, the cost estimate, and the
  figures.

### Where each result in the report comes from

| report | produced by |
|---|---|
| Table 2 (main results), Table 3 (ablations), Figure 3 (EM vs ratio) | `compress.py` + `infer.py` + `analyze.py` |
| Table 5 (other small LMs) | `compress.py --groups small_lm --small-lm gpt2` (etc.), then `infer.py` |
| distribution alignment (GPT-2-Alpaca) | `train_alignment.py`, then `compress.py --small-lm gpt2-alpaca` |
| LLM-generation baseline | `llm_generation_baseline.py`, then `infer.py` |
| Table 6 (latency) | `latency.py` |
| Table 7 (cost), generation length, "what survives compression" | `analyze.py` |
| Section 8 (server logs) | `log_experiment.py build`, `infer.py`, `log_experiment.py report` |

---

## 6. How to run it

* **Just the method, on a laptop:** `python scripts/demo.py`, or the Python example in the README.
* **The full study, on a free GPU:** open the notebook in Colab
  ([direct link](https://colab.research.google.com/github/Mehdi-Abbas/LLMLingua/blob/main/notebooks/LLMLingua_Colab.ipynb)),
  choose a T4 GPU and click *Run all*.  Results are saved to Google Drive.  A rerun skips everything
  already finished, so the study can be spread over several sessions or Google accounts.
* **One setting by hand:**
  ```bash
  python scripts/compress.py --settings llmlingua_20x llmlingua_keep_question_20x
  python scripts/infer.py --settings llmlingua_20x llmlingua_keep_question_20x
  python scripts/analyze.py
  ```
* **Against an API instead of a local GPU:** `infer.py --backend openai --model <name>` with
  `OPENAI_BASE_URL` set (any OpenAI-compatible server, including Ollama on a laptop).

---

## 7. Tests

`tests/test_llmlingua.py` runs on CPU with GPT-2 and checks, among other things:

* the KV-cached prefix scores equal a full forward pass (`test_prefix_scoring_matches_full_forward`);
* Eq. 2 and the demonstration selection rule;
* ITPC hits its rate, and the full method reaches 5x and 20x;
* every ablation switch runs and compresses;
* `keep_question` leaves the question unchanged and still meets the overall budget;
* the baselines respect their budgets;
* answer extraction on typical model outputs.
