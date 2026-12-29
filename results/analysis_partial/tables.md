# Results

Target LLM outputs from `results/generations/qwen2.5-7b-instruct`.

### Main results (cf. paper Table 2)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| full_shot | 1319 | 82.26 | 80.21 | 84.31 | 2374 | 1.0 |  |  | 78.85 | 2366 | 1 |
| one_shot | 1319 | 79.38 | 77.18 | 81.5 | 431 | 5.5 | -2.88 | 0.0039 | 77.1 | 422 | 6 |
| zero_shot | 1319 | 77.03 | 74.68 | 79.23 | 9 | 263.8 | -5.23 | 0.0 | 48.75 | 11 | 215 |
| llmlingua_5x | 1319 | 77.48 | 75.28 | 79.68 | 480 | 4.9 | -4.78 | 0.0 | 79.08 | 446 | 5 |
| llmlingua_14x | 1319 | 78.7 | 76.5 | 80.82 | 166 | 14.3 | -3.56 | 0.0003 | 77.41 | 171 | 14 |
| llmlingua_20x | 1319 | 68.54 | 66.19 | 71.04 | 121 | 19.6 | -13.72 | 0.0 | 77.33 | 117 | 20 |
| selective_context_5x | 1319 | 78.47 | 76.35 | 80.67 | 463 | 5.1 | -3.79 | 0.0002 | 53.98 | 452 | 5 |
| sentence_selection_5x | 1319 | 83.09 | 81.2 | 85.06 | 480 | 4.9 | 0.83 | 0.4249 |  |  |  |
| selective_context_14x | 1319 | 78.01 | 75.82 | 80.14 | 167 | 14.2 | -4.25 | 0.0 | 52.99 | 218 | 11 |
| sentence_selection_14x | 1319 | 83.4 | 81.43 | 85.29 | 167 | 14.2 | 1.14 | 0.2607 | 72.33 | 230 | 10 |
| selective_context_20x | 1319 | 76.12 | 73.92 | 78.47 | 120 | 19.8 | -6.14 | 0.0 | 44.2 | 157 | 15 |
| sentence_selection_20x | 1319 | 84.15 | 82.11 | 85.97 | 121 | 19.6 | 1.9 | 0.0535 | 66.67 | 195 | 12 |

### Ablations at 5x (cf. paper Table 3)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llmlingua_5x | 1319 | 77.48 | 75.28 | 79.68 | 480 | 4.9 | -4.78 | 0.0 | 79.08 | 446 | 5 |
| llmlingua_no_alignment_5x__llama2-7b | 512 | 79.49 | 75.98 | 83.01 | 478 | 5.0 | -4.1 | 0.0065 | 78.62 | 452 | 5 |
| llmlingua_keep_question_5x | 1319 | 77.79 | 75.51 | 79.98 | 480 | 4.9 | -4.47 | 0.0 |  |  |  |
| llmlingua_keep_question_20x | 1319 | 78.85 | 76.65 | 80.89 | 118 | 20.1 | -3.41 | 0.0005 |  |  |  |

### Different small LMs (cf. paper Table 5)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llmlingua_5x | 1319 | 77.48 | 75.28 | 79.68 | 480 | 4.9 | -4.78 | 0.0 | 79.08 | 446 | 5 |
| llmlingua_14x | 1319 | 78.7 | 76.5 | 80.82 | 166 | 14.3 | -3.56 | 0.0003 | 77.41 | 171 | 14 |
| llmlingua_20x | 1319 | 68.54 | 66.19 | 71.04 | 121 | 19.6 | -13.72 | 0.0 | 77.33 | 117 | 20 |

### Generation length and compression time

| setting | gen_tokens | prompt_tokens | compress_seconds | prepare_seconds |
|---|---|---|---|---|
| full_shot | 265.0 | 2441.7 | 1.59 | 0.0 |
| one_shot | 273.9 | 498.7 | 0.31 | 0.0 |
| zero_shot | 276.1 | 75.7 | 0.05 | 0.0 |
| llmlingua_5x | 269.6 | 547.7 | 10.43 | 3.98 |
| llmlingua_14x | 264.1 | 232.7 | 7.57 | 3.38 |
| llmlingua_20x | 265.0 | 185.4 | 325.27 | 3.46 |
| selective_context_5x | 276.3 | 530.7 | 8.65 | 0.0 |
| sentence_selection_5x | 239.2 | 547.7 | 10.3 | 0.0 |
| selective_context_14x | 274.2 | 234.7 | 3.6 | 0.0 |
| sentence_selection_14x | 249.8 | 234.7 | 19.85 | 0.0 |
| selective_context_20x | 277.7 | 187.7 | 3.16 | 0.0 |
| sentence_selection_20x | 243.0 | 188.7 | 19.73 | 0.0 |
| llmlingua_no_alignment_5x__llama2-7b | 271.2 | 545.0 | 12.07 | 4.74 |
| llmlingua_keep_question_5x | 269.1 | 547.7 | 11.03 | 5.04 |
| llmlingua_keep_question_20x | 263.6 | 185.7 | 8.84 | 4.12 |

### Inference cost for the full GSM8K test set at GPT-3.5-Turbo-0301 pricing (Table 7 analogue)

| setting | prompt tokens / q | gen tokens / q | est. cost ($) |
|---|---|---|---|
| full_shot | 2441.7 | 265.0 | 7.14 |
| llmlingua_5x | 547.7 | 269.6 | 2.16 |
| llmlingua_14x | 232.7 | 264.1 | 1.31 |
| llmlingua_20x | 185.4 | 265.0 | 1.19 |

### What survives compression? (share of tokens kept, by token type)

| setting | digits | operators (+-*/=$) | words | newline |
|---|---|---|---|---|
| llmlingua_5x | 59% (n=155) | 80% (n=69) | 80% (n=341) | 79% (n=24) |
| llmlingua_14x | 45% (n=75) | 49% (n=35) | 62% (n=156) | 36% (n=11) |
| llmlingua_20x | 31% (n=75) | 37% (n=35) | 47% (n=156) | 18% (n=11) |

