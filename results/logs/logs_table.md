### Log compression (extension)

First 40 logs.

| setting | ratio | ctx tokens | answer kept verbatim (%) | answer core kept (%) | target QA acc (%) |
|---|---|---|---|---|---|
| full | 1.0x | 2926 | 100.0 | 100.0 | 90.0 |
| itpc_only_20x | 19.7x | 149 | 0.0 | 0.0 | 0.0 |
| itpc_only_5x | 4.8x | 611 | 0.0 | 17.5 | 0.0 |
| llmlingua_10x | 10.0x | 294 | 2.5 | 22.5 | 5.0 |
| llmlingua_20x | 19.7x | 148 | 0.0 | 12.5 | 0.0 |
| llmlingua_5x | 5.0x | 583 | 10.0 | 30.0 | 7.5 |
| llmlingua_question_20x | 19.8x | 148 | 0.0 | 35.0 | 2.5 |
| llmlingua_question_5x | 5.0x | 583 | 12.5 | 60.0 | 15.0 |
| random_tokens_20x | 19.9x | 147 | 0.0 | 5.0 | 0.0 |
| random_tokens_5x | 5.0x | 590 | 0.0 | 12.5 | 0.0 |
| selective_context_20x | 20.1x | 145 | 27.5 | 40.0 | 5.0 |
| selective_context_5x | 5.0x | 580 | 45.0 | 60.0 | 5.0 |
