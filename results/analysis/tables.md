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
| random_selection_5x | 1319 | 79.76 | 77.48 | 81.88 | 476 | 5.0 | -2.5 | 0.0095 |  |  |  |
| selective_context_14x | 1319 | 78.01 | 75.82 | 80.14 | 167 | 14.2 | -4.25 | 0.0 | 52.99 | 218 | 11 |
| sentence_selection_14x | 1319 | 83.4 | 81.43 | 85.29 | 167 | 14.2 | 1.14 | 0.2607 | 72.33 | 230 | 10 |
| random_selection_14x | 1319 | 78.17 | 75.97 | 80.21 | 168 | 14.1 | -4.09 | 0.0003 |  |  |  |
| selective_context_20x | 1319 | 76.12 | 73.92 | 78.47 | 120 | 19.8 | -6.14 | 0.0 | 44.2 | 157 | 15 |
| sentence_selection_20x | 1319 | 84.15 | 82.11 | 85.97 | 121 | 19.6 | 1.9 | 0.0535 | 66.67 | 195 | 12 |
| random_selection_20x | 1319 | 79.08 | 76.8 | 81.12 | 129 | 18.4 | -3.18 | 0.0018 |  |  |  |
| llm_generation_i4_5x | 1319 | 84.61 | 82.56 | 86.58 | 421 | 5.6 | 2.35 | 0.0207 | 71.87 | 496 | 5 |
| llm_generation_i7_5x | 1319 | 80.97 | 78.85 | 83.02 | 266 | 8.9 | -1.29 | 0.1868 | 71.87 | 496 | 5 |
| llm_generation_i4_20x | 1319 | 84.61 | 82.64 | 86.5 | 429 | 5.5 | 2.35 | 0.0192 | 56.33 | 188 | 20 |
| llm_generation_i7_20x | 1319 | 81.05 | 78.92 | 83.09 | 266 | 8.9 | -1.21 | 0.2047 | 56.33 | 188 | 20 |

### Ablations at 5x (cf. paper Table 3)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llmlingua_5x | 1319 | 77.48 | 75.28 | 79.68 | 480 | 4.9 | -4.78 | 0.0 | 79.08 | 446 | 5 |
| llmlingua_no_itpc_5x | 1319 | 79.61 | 77.41 | 81.73 | 481 | 4.9 | -2.65 | 0.0083 | 72.93 | 453 | 5 |
| llmlingua_no_budget_ctrl_5x | 1319 | 2.12 | 1.36 | 2.96 | 479 | 5.0 | -80.14 | 0.0 | 73.62 | 486 | 5 |
| llmlingua_no_dynamic_ratio_5x | 1319 | 54.74 | 52.08 | 57.32 | 476 | 5.0 | -27.52 | 0.0 | 77.26 | 457 | 5 |
| llmlingua_random_bc_5x | 1319 | 78.77 | 76.57 | 80.89 | 476 | 5.0 | -3.49 | 0.0003 | 72.78 | 477 | 5 |
| llmlingua_no_alignment_5x__llama2-7b | 1319 | 77.33 | 75.13 | 79.45 | 478 | 5.0 | -4.93 | 0.0 | 78.62 | 452 | 5 |
| remove_stopwords | 1319 | 79.83 | 77.63 | 81.88 | 1796 | 1.3 | -2.43 | 0.0122 | 76.27 | 1882 | 1.3 |
| llmlingua_keep_question_5x | 1319 | 77.79 | 75.51 | 79.98 | 480 | 4.9 | -4.47 | 0.0 |  |  |  |
| llmlingua_keep_question_20x | 1319 | 78.85 | 76.65 | 80.89 | 118 | 20.1 | -3.41 | 0.0005 |  |  |  |
| llmlingua_no_budget_ctrl_keep_question_5x | 1319 | 75.89 | 73.54 | 78.17 | 475 | 5.0 | -6.37 | 0.0 |  |  |  |
| llmlingua_no_dynamic_ratio_keep_question_5x | 1319 | 77.41 | 75.21 | 79.53 | 486 | 4.9 | -4.85 | 0.0 |  |  |  |

### Different small LMs (cf. paper Table 5)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llmlingua_5x | 1319 | 77.48 | 75.28 | 79.68 | 480 | 4.9 | -4.78 | 0.0 | 79.08 | 446 | 5 |
| llmlingua_14x | 1319 | 78.7 | 76.5 | 80.82 | 166 | 14.3 | -3.56 | 0.0003 | 77.41 | 171 | 14 |
| llmlingua_20x | 1319 | 68.54 | 66.19 | 71.04 | 121 | 19.6 | -13.72 | 0.0 | 77.33 | 117 | 20 |
| llmlingua_5x__gpt2 | 1319 | 80.44 | 78.17 | 82.49 | 475 | 5.0 | -1.82 | 0.0566 |  |  |  |
| llmlingua_14x__gpt2 | 1319 | 79.53 | 77.48 | 81.58 | 173 | 13.7 | -2.73 | 0.0061 |  |  |  |
| llmlingua_20x__gpt2 | 1319 | 72.4 | 69.9 | 74.68 | 119 | 19.9 | -9.86 | 0.0 |  |  |  |
| llmlingua_5x__gpt2-alpaca | 1319 | 79.53 | 77.41 | 81.65 | 477 | 5.0 | -2.73 | 0.0046 | 77.02 | 447 | 5 |
| llmlingua_14x__gpt2-alpaca | 1319 | 79.61 | 77.41 | 81.65 | 174 | 13.6 | -2.65 | 0.0072 | 76.42 | 173 | 14 |
| llmlingua_20x__gpt2-alpaca | 1319 | 73.69 | 71.34 | 75.97 | 119 | 19.9 | -8.57 | 0.0 | 76.27 | 128 | 18 |
| llmlingua_5x__qwen2.5-0.5b-instruct | 1319 | 71.95 | 69.6 | 74.22 | 479 | 5.0 | -10.31 | 0.0 |  |  |  |
| llmlingua_14x__qwen2.5-0.5b-instruct | 1319 | 67.32 | 64.9 | 69.83 | 171 | 13.9 | -14.94 | 0.0 |  |  |  |
| llmlingua_20x__qwen2.5-0.5b-instruct | 1319 | 67.17 | 64.75 | 69.75 | 120 | 19.8 | -15.09 | 0.0 |  |  |  |
| llmlingua_5x__qwen2.5-0.5b | 1319 | 77.63 | 75.36 | 79.83 | 471 | 5.0 | -4.62 | 0.0 |  |  |  |
| llmlingua_14x__qwen2.5-0.5b | 1319 | 67.78 | 65.35 | 70.2 | 171 | 13.9 | -14.48 | 0.0 |  |  |  |
| llmlingua_20x__qwen2.5-0.5b | 1319 | 67.78 | 65.28 | 70.28 | 121 | 19.6 | -14.48 | 0.0 |  |  |  |

### Extra compression ratios (cf. paper Figure 3)

| setting | n | EM | EM_ci_low | EM_ci_high | ctx_tokens | ratio | delta_vs_full | mcnemar_p_vs_full | paper_EM | paper_tokens | paper_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llmlingua_2x | 500 | 80.4 | 76.8 | 83.8 | 1186 | 2.0 | -3.0 | 0.0627 |  |  |  |
| llmlingua_3x | 500 | 81.2 | 77.6 | 84.6 | 791 | 3.0 | -2.2 | 0.1849 |  |  |  |
| llmlingua_10x | 500 | 83.2 | 79.6 | 86.2 | 242 | 9.8 | -0.2 | 1.0 |  |  |  |
| selective_context_10x | 500 | 76.0 | 72.2 | 79.4 | 240 | 9.9 | -7.4 | 0.0 |  |  |  |
| sentence_selection_10x | 500 | 84.8 | 81.6 | 87.8 | 237 | 10.0 | 1.4 | 0.4101 |  |  |  |
| llmlingua_25x | 500 | 72.0 | 68.2 | 76.0 | 97 | 24.5 | -11.4 | 0.0 |  |  |  |
| selective_context_25x | 500 | 78.4 | 74.8 | 81.8 | 94 | 25.3 | -5.0 | 0.0052 |  |  |  |
| sentence_selection_25x | 500 | 85.8 | 82.6 | 88.8 | 95 | 25.0 | 2.4 | 0.148 |  |  |  |
| llmlingua_30x | 500 | 73.6 | 69.6 | 77.2 | 80 | 29.7 | -9.8 | 0.0 |  |  |  |
| selective_context_30x | 500 | 78.6 | 74.8 | 82.2 | 77 | 30.8 | -4.8 | 0.0063 |  |  |  |
| sentence_selection_30x | 500 | 82.4 | 79.2 | 85.8 | 75 | 31.7 | -1.0 | 0.6201 |  |  |  |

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
| random_selection_5x | 259.0 | 542.7 | 1.06 | 0.0 |
| selective_context_14x | 274.2 | 234.7 | 3.6 | 0.0 |
| sentence_selection_14x | 249.8 | 234.7 | 19.85 | 0.0 |
| random_selection_14x | 262.0 | 234.7 | 0.38 | 0.0 |
| selective_context_20x | 277.7 | 187.7 | 3.16 | 0.0 |
| sentence_selection_20x | 243.0 | 188.7 | 19.73 | 0.0 |
| random_selection_20x | 266.0 | 195.7 | 0.36 | 0.0 |
| llmlingua_no_itpc_5x | 267.7 | 548.7 | 11.7 | 5.24 |
| llmlingua_no_budget_ctrl_5x | 399.7 | 492.4 | 317.48 | 6.66 |
| llmlingua_no_dynamic_ratio_5x | 278.0 | 531.1 | 359.22 | 5.16 |
| llmlingua_random_bc_5x | 273.2 | 543.7 | 12.09 | 5.26 |
| llmlingua_no_alignment_5x__llama2-7b | 270.6 | 545.7 | 12.07 | 4.74 |
| remove_stopwords | 261.1 | 1863.7 | 1.4 | 0.0 |
| llmlingua_keep_question_5x | 269.1 | 547.7 | 11.03 | 5.04 |
| llmlingua_keep_question_20x | 263.6 | 185.7 | 8.84 | 4.12 |
| llmlingua_no_budget_ctrl_keep_question_5x | 279.1 | 542.7 | 13.91 | 5.66 |
| llmlingua_no_dynamic_ratio_keep_question_5x | 273.2 | 553.7 | 9.3 | 4.14 |
| llmlingua_5x__gpt2 | 262.0 | 542.7 | 2.7 | 0.39 |
| llmlingua_14x__gpt2 | 267.3 | 240.7 | 0.87 | 0.25 |
| llmlingua_20x__gpt2 | 260.0 | 180.5 | 42.28 | 0.33 |
| llmlingua_5x__gpt2-alpaca | 271.5 | 544.7 | 3.15 | 0.56 |
| llmlingua_14x__gpt2-alpaca | 266.6 | 241.7 | 0.86 | 0.24 |
| llmlingua_20x__gpt2-alpaca | 260.7 | 180.8 | 40.19 | 0.25 |
| llmlingua_5x__qwen2.5-0.5b-instruct | 262.2 | 544.2 | 117.72 | 1.19 |
| llmlingua_14x__qwen2.5-0.5b-instruct | 256.1 | 231.9 | 116.65 | 0.83 |
| llmlingua_20x__qwen2.5-0.5b-instruct | 252.8 | 180.9 | 115.98 | 0.82 |
| llmlingua_5x__qwen2.5-0.5b | 276.9 | 538.7 | 3.58 | 0.99 |
| llmlingua_14x__qwen2.5-0.5b | 258.5 | 231.9 | 116.15 | 0.81 |
| llmlingua_20x__qwen2.5-0.5b | 254.5 | 181.9 | 115.05 | 0.8 |
| llmlingua_2x | 266.0 | 1253.0 | 21.22 | 9.57 |
| llmlingua_3x | 261.9 | 858.0 | 15.42 | 6.86 |
| llmlingua_10x | 269.8 | 309.0 | 9.09 | 4.22 |
| selective_context_10x | 269.3 | 307.0 | 6.02 | 0.0 |
| sentence_selection_10x | 248.7 | 304.0 | 10.15 | 0.0 |
| llmlingua_25x | 260.1 | 160.5 | 341.56 | 4.24 |
| selective_context_25x | 273.6 | 161.0 | 3.12 | 0.0 |
| sentence_selection_25x | 248.0 | 162.0 | 19.64 | 0.0 |
| llmlingua_30x | 258.2 | 143.4 | 345.67 | 4.24 |
| selective_context_30x | 266.4 | 144.0 | 3.31 | 0.0 |
| sentence_selection_30x | 262.9 | 142.0 | 29.05 | 0.0 |
| llm_generation_i4_5x | 289.7 | 487.7 | 8.22 | 0.0 |
| llm_generation_i7_5x | 264.4 | 332.7 | 8.22 | 0.0 |
| llm_generation_i4_20x | 289.1 | 495.7 | 8.22 | 0.0 |
| llm_generation_i7_20x | 264.3 | 332.7 | 8.22 | 0.0 |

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

### Latency per request, batch size 1 (cf. paper Table 6)

| setting | compression (s) | target LLM (s) | end-to-end (s) | prompt tok | gen tok |
|---|---|---|---|---|---|
| full_shot | 0.00 | 8.13 | 8.13 | 2440 | 274 |
| llmlingua_2x | 9.57 | 7.29 | 16.86 | 1252 | 272 |
| llmlingua_5x | 3.98 | 6.97 | 10.94 | 546 | 273 |
| llmlingua_10x | 4.22 | 7.04 | 11.26 | 308 | 279 |
| llmlingua_20x | 3.46 | 6.95 | 10.41 | 184 | 277 |

