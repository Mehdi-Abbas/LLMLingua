"""
target_llm.py
=============

The *black-box* target LLM (stage III of Figure 1).  LLMLingua never touches
its weights; we only send it (compressed) prompts and read the generations.

Three interchangeable backends share one interface,
``generate(prompts) -> List[Generation]``:

* ``vllm``   - fastest; batched generation on a GPU (Colab T4).
* ``hf``     - plain Hugging Face ``generate`` with left-padded batches,
               a fallback when vLLM cannot be installed.
* ``openai`` - any OpenAI-compatible HTTP endpoint (OpenAI, Groq, Gemini's
               OpenAI endpoint, a local Ollama server, ...).  Configure with
               ``OPENAI_BASE_URL`` and ``OPENAI_API_KEY``.

Decoding is greedy (temperature 0) everywhere, as in the paper.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence

DEFAULT_STOP = ["\nQuestion:", "\n\nQuestion"]


@dataclass
class Generation:
    text: str
    prompt_tokens: int       # tokens the LLM actually processed (incl. chat template)
    completion_tokens: int
    seconds: float           # wall-clock time of the call (per batch for batched backends)


def _truncate(text: str, stop: Sequence[str]) -> str:
    """Cut a generation at the first stop string (HF/OpenAI may overrun)."""
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


class TargetLLM:
    """Common interface."""

    name: str = "target"

    def generate(self, prompts: List[str], max_tokens: int = 400, stop: Sequence[str] = DEFAULT_STOP) -> List[Generation]:
        raise NotImplementedError

    def count_tokens(self, text: str) -> int:
        raise NotImplementedError


# ---------------------------------------------------------------------- #
class VLLMTarget(TargetLLM):
    def __init__(self, model: str, chat: bool = True, quantization: Optional[str] = None,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.88,
                 dtype: str = "half", seed: int = 0, **kw) -> None:
        from vllm import LLM

        self.name, self.chat = model, chat
        self.llm = LLM(model=model, quantization=quantization, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, seed=seed, **kw)
        self.tok = self.llm.get_tokenizer()

    def _format(self, p: str) -> str:
        if not self.chat:
            return p
        return self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts, max_tokens=400, stop=DEFAULT_STOP):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=list(stop))
        t0 = time.perf_counter()
        outs = self.llm.generate([self._format(p) for p in prompts], sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        return [Generation(o.outputs[0].text, len(o.prompt_token_ids), len(o.outputs[0].token_ids), dt) for o in outs]


# ---------------------------------------------------------------------- #
class HFTarget(TargetLLM):
    def __init__(self, model: str, chat: bool = True, batch_size: int = 8, load_in_4bit: bool = False,
                 device: Optional[str] = None, **kw) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name, self.chat, self.batch_size = model, chat, batch_size
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        cuda = torch.cuda.is_available() if device is None else device.startswith("cuda")
        load = {"low_cpu_mem_usage": True}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        if cuda:
            load["device_map"] = "auto"
        dtype = torch.float16 if cuda else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype, **load)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dtype, **load)
        self.model.eval()

    def _format(self, p: str) -> str:
        if not self.chat:
            return p
        return self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

    def count_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts, max_tokens=400, stop=DEFAULT_STOP):
        import torch

        res: List[Generation] = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = [self._format(p) for p in prompts[i : i + self.batch_size]]
            enc = self.tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                                          stop_strings=list(stop), tokenizer=self.tok,
                                          pad_token_id=self.tok.pad_token_id)
            dt = time.perf_counter() - t0
            n_in = enc["input_ids"].shape[1]
            for j in range(len(chunk)):
                new = out[j, n_in:]
                new = new[new != self.tok.pad_token_id]
                text = _truncate(self.tok.decode(new, skip_special_tokens=True), stop)
                res.append(Generation(text, int(enc["attention_mask"][j].sum()), int(new.shape[0]), dt))
        return res


# ---------------------------------------------------------------------- #
class OpenAICompatTarget(TargetLLM):
    """Chat-completions over HTTP with retry/backoff for free-tier rate limits."""

    def __init__(self, model: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 concurrency: int = 4, max_retries: int = 8, **kw) -> None:
        self.name = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.concurrency, self.max_retries = concurrency, max_retries

    def count_tokens(self, text: str) -> int:
        from .utils import gpt35_tokens

        return gpt35_tokens(text)

    def _one(self, prompt: str, max_tokens: int, stop: Sequence[str]) -> Generation:
        body = json.dumps({
            "model": self.name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": max_tokens, "stop": list(stop)[:4],
        }).encode()
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        delay = 2.0
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    d = json.loads(r.read())
                u = d.get("usage") or {}
                text = d["choices"][0]["message"]["content"] or ""
                return Generation(_truncate(text, stop), u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
                                  time.perf_counter() - t0)
            except Exception:  # 429 / 5xx / timeouts: exponential backoff
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60)
        raise RuntimeError("unreachable")

    def generate(self, prompts, max_tokens=400, stop=DEFAULT_STOP):
        with ThreadPoolExecutor(self.concurrency) as ex:
            return list(ex.map(lambda p: self._one(p, max_tokens, stop), prompts))


def make_target(backend: str, model: str, **kw) -> TargetLLM:
    backend = backend.lower()
    if backend == "vllm":
        return VLLMTarget(model, **kw)
    if backend == "hf":
        return HFTarget(model, **kw)
    if backend in ("openai", "api"):
        return OpenAICompatTarget(model, **kw)
    raise ValueError(f"unknown backend {backend!r}")
