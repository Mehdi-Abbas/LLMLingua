"""
llmlingua_repro
===============

A from-scratch, documented re-implementation of

    Huiqiang Jiang, Qianhui Wu, Chin-Yew Lin, Yuqing Yang, Lili Qiu.
    "LLMLingua: Compressing Prompts for Accelerated Inference of Large
    Language Models."  EMNLP 2023.  arXiv:2310.05736

built for the DS5007 (NLP, Fall 2026) class project.

Modules
-------
small_lm           token surprisal + incremental KV cache with the small LM M_s
budget_controller  Algorithm 1 (coarse, demonstration-level compression)
itpc               Algorithm 2 (iterative token-level prompt compression)
compressor         the full LLMLingua pipeline + ablation switches
baselines          Selective-Context, sentence selection, random, stop words, ...
gsm8k              data, prompt format, answer extraction / exact match
target_llm         black-box target LLM backends (vLLM / HF / OpenAI-compatible)
experiments        registry of all experimental settings
"""

from .compressor import CompressionPlan, CompressionResult, LLMLingua, LLMLinguaConfig
from .small_lm import SmallLM

__all__ = ["SmallLM", "LLMLingua", "LLMLinguaConfig", "CompressionPlan", "CompressionResult"]
__version__ = "1.0.0"
