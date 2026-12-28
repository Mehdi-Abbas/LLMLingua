"""
small_lm.py
===========

Thin wrapper around a *small* causal language model (the paper's M_s).

LLMLingua never generates text with the small model.  It only needs one
quantity from it: the per-token *self-information* (surprisal)

        I(x_i) = -log p(x_i | x_<i)

which the paper loosely calls the token's "perplexity" (PPL).  High-surprisal
tokens carry more information and are kept; low-surprisal (predictable)
tokens are dropped.

This module provides three primitives used by every compressor in the repo:

* :meth:`SmallLM.token_losses`     - surprisal of every token of a sequence in
                                     ONE forward pass (with a sliding window if
                                     the sequence is longer than the model's
                                     context).  Used by Selective-Context and by
                                     the "w/o iterative compression" ablation.
* :meth:`SmallLM.sequence_ppl`     - mean surprisal of a whole text; used by the
                                     budget controller to rank demonstrations.
* :class:`PrefixState`             - an incrementally-built KV cache of the
                                     *already compressed* prefix.  This is the
                                     data structure that makes the Iterative
                                     Token-level Prompt Compression (ITPC,
                                     Algorithm 2) cheap: each new segment is
                                     scored conditioned on the compressed
                                     prefix without recomputing it.

Everything works with any Hugging Face causal LM (GPT-2, Qwen2.5, Llama-2,
...), on CPU or GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # transformers >= 4.36
    from transformers import DynamicCache
except ImportError:  # pragma: no cover - very old transformers
    DynamicCache = None


def _pick_device(device: Optional[str]) -> str:
    """Return the requested device, or the best one available."""
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SmallLM:
    """A small causal LM used purely as a token-surprisal estimator.

    Parameters
    ----------
    model_name:
        Any Hugging Face causal-LM id, e.g. ``"gpt2"``,
        ``"Qwen/Qwen2.5-0.5B"`` or ``"NousResearch/Llama-2-7b-chat-hf"``
        (the latter mirrors the official LLMLingua default).
    device:
        ``"cuda"``, ``"cpu"`` or ``"mps"``; auto-detected when ``None``.
    dtype:
        Torch dtype name.  ``"auto"`` picks float16 on GPU and float32 on CPU.
    load_in_8bit:
        Load weights in 8-bit through bitsandbytes (useful to fit a 7B model
        next to something else on a 16 GB T4).
    max_context:
        Override the context window (defaults to the model's
        ``max_position_embeddings``, capped at 4096 to bound memory).
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        device: Optional[str] = None,
        dtype: str = "auto",
        load_in_8bit: bool = False,
        max_context: Optional[int] = None,
    ) -> None:
        self.model_name = model_name
        self.device = _pick_device(device)

        if dtype == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # We handle long inputs ourselves (sliding window), silence the length warning.
        self.tokenizer.model_max_length = int(1e9)

        load_kwargs = {"low_cpu_mem_usage": True}
        if load_in_8bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto"
        elif self.device == "cuda":
            # Stream the weights straight to the GPU.  Loading a 7B fp16 model
            # (13.5 GB) into CPU RAM first would crash a free Colab (12.7 GB RAM).
            load_kwargs["device_map"] = {"": 0}
        # `dtype=` is the new (transformers >= 4.56) spelling, `torch_dtype=` the old one.
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype, **load_kwargs)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, **load_kwargs)
        if "device_map" not in load_kwargs:
            self.model.to(self.device)
        self.model.eval()

        cfg_ctx = getattr(self.model.config, "max_position_embeddings", None) or 1024
        self.max_context = int(max_context or min(cfg_ctx, 4096))

        # A "start-of-sequence" token used as pure context so that the very
        # first real token also gets a conditional probability p(x_1 | <s>).
        # GPT-2 / Qwen have no BOS, so their end-of-text token plays that role
        # (this is exactly how they were trained between documents).
        bos = self.tokenizer.bos_token_id
        if bos is None:
            bos = self.tokenizer.eos_token_id
        self.bos_id: int = int(bos)

    # ------------------------------------------------------------------ #
    # Tokenisation helpers
    # ------------------------------------------------------------------ #
    def encode(self, text: str) -> List[int]:
        """Tokenise *without* special tokens (we manage BOS ourselves)."""
        if not text:
            return []
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    # ------------------------------------------------------------------ #
    # Core forward pass
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _forward(self, ids: List[int], past=None, use_cache: bool = True):
        """Run the model on ``ids`` (optionally continuing ``past``).

        Returns ``(logits[seq, vocab] as float32, past_key_values)``.
        ``use_cache=False`` skips building a KV cache (saves ~1.3 GB for a
        2.4k-token pass of a 7B model, which matters on a 16 GB T4).
        """
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.model.device)
        out = self.model(input_ids=input_ids, past_key_values=past, use_cache=use_cache)
        return out.logits[0].float(), (out.past_key_values if use_cache else None)

    @staticmethod
    def _surprisal(logits: torch.Tensor, targets: List[int]) -> torch.Tensor:
        """-log p(target_t | logits_t) for each row t (natural log, nats)."""
        tgt = torch.tensor(targets, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, tgt, reduction="none")

    @torch.no_grad()
    def token_losses(self, ids: List[int], stride: Optional[int] = None) -> List[float]:
        """Surprisal of every token in ``ids`` in a single (non-iterative) pass.

        Each token is conditioned on the *original* preceding tokens, which is
        exactly the independence assumption the paper criticises in
        Selective-Context (Eq. 4).  If the sequence is longer than the model's
        context window a sliding window is used: every window re-reads
        ``max_context - stride`` tokens of left context.
        """
        if not ids:
            return []
        full = [self.bos_id] + list(ids)
        window = self.max_context
        stride = stride or max(1, window // 2)
        losses: List[Optional[float]] = [None] * len(ids)

        start = 0
        while True:
            end = min(start + window, len(full))
            logits, _ = self._forward(full[start:end], use_cache=False)
            # logits[t] predicts full[start + t + 1]
            tgt_positions = range(start + 1, end)
            l = self._surprisal(logits[:-1], full[start + 1 : end]).tolist()
            for pos, val in zip(tgt_positions, l):
                if losses[pos - 1] is None:  # keep the estimate with the most context
                    losses[pos - 1] = val
            if end == len(full):
                break
            start += stride
        return [float(x) for x in losses]

    @torch.no_grad()
    def sequence_ppl(self, text: str) -> float:
        """Perplexity exp(mean surprisal) of a whole text (Algorithm 1, line 3)."""
        losses = self.token_losses(self.encode(text))
        if not losses:
            return 0.0
        return math.exp(sum(losses) / len(losses))

    # ------------------------------------------------------------------ #
    # Incremental prefix state (KV cache of the compressed prompt)
    # ------------------------------------------------------------------ #
    def new_prefix(self) -> "PrefixState":
        """An empty compressed prefix containing only the BOS context token."""
        state = PrefixState(lm=self)
        state.append([self.bos_id], is_context_only=True)
        return state


@dataclass
class PrefixState:
    """KV cache of the compressed tokens kept so far (``s̃_<j`` in Eq. 5).

    The cache always ends with the logits of the last kept token, so the
    surprisal of the *first* token of the next segment is also available.

    ``kept_ids`` are the real compressed prompt tokens (BOS excluded).
    """

    lm: SmallLM
    kept_ids: List[int] = field(default_factory=list)
    _all_ids: List[int] = field(default_factory=list)  # BOS + kept_ids
    _past: object = None
    _last_logits: Optional[torch.Tensor] = None

    # -- bookkeeping -------------------------------------------------------
    @property
    def length(self) -> int:
        return len(self._all_ids)

    def clone(self) -> "PrefixState":
        """Deep copy (used to fork the shared demonstration prefix per question)."""
        import copy

        new = PrefixState(lm=self.lm)
        new.kept_ids = list(self.kept_ids)
        new._all_ids = list(self._all_ids)
        new._past = copy.deepcopy(self._past)
        new._last_logits = None if self._last_logits is None else self._last_logits.clone()
        return new

    def _rebuild(self, keep_last: int) -> None:
        """Re-encode only the last ``keep_last`` prefix tokens.

        Needed for short-context models (GPT-2: 1024 tokens) when the
        compressed prefix plus the next segment no longer fit.  The oldest
        compressed tokens simply fall out of the small LM's view, a standard
        sliding-window approximation.
        """
        tail = self._all_ids[-keep_last:]
        if tail[0] != self.lm.bos_id:
            tail = [self.lm.bos_id] + tail[1:]
        logits, past = self.lm._forward(tail)
        self._past, self._last_logits = past, logits[-1:]

    def _ensure_room(self, n_new: int) -> None:
        if self._past is None:
            return
        cached = _cache_len(self._past)
        if cached + n_new > self.lm.max_context:
            keep = max(1, self.lm.max_context - n_new - 1)
            self._rebuild(keep)

    # -- main API ----------------------------------------------------------
    @torch.no_grad()
    def score(self, segment_ids: List[int]) -> List[float]:
        """Surprisal of each token of ``segment_ids`` given the compressed prefix.

        Implements p(s_{j,i} | s_{j,<i}, s̃_<j) of Eq. 5: the prefix is the
        *compressed* history, while the segment itself is still original
        text.  The cache is restored afterwards, so scoring has no side
        effects.
        """
        if not segment_ids:
            return []
        self._ensure_room(len(segment_ids))
        prefix_len = _cache_len(self._past) if self._past is not None else 0
        logits, past = self.lm._forward(segment_ids, past=self._past)
        # Prediction for segment token 0 comes from the prefix's last logits,
        # prediction for token t (t>0) from segment position t-1.
        pred = torch.cat([self._last_logits, logits[:-1]], dim=0) if self._last_logits is not None else logits[:-1]
        targets = segment_ids if self._last_logits is not None else segment_ids[1:]
        losses = self.lm._surprisal(pred, targets).tolist()
        if self._last_logits is None:  # only happens if prefix is empty
            losses = [float("inf")] + losses
        # Roll the cache back to the compressed prefix only.
        self._past = _crop_cache(past, prefix_len)
        return losses

    @torch.no_grad()
    def append(self, ids: List[int], is_context_only: bool = False) -> None:
        """Append kept tokens to the compressed prefix (extends the KV cache).

        This is the "conditioned perplexity calculation of compressed
        results (using KV cache)" term ``L/τ`` in the paper's cost model,
        Eq. 9.
        """
        if not ids:
            return
        self._ensure_room(len(ids))
        logits, past = self.lm._forward(ids, past=self._past)
        self._past, self._last_logits = past, logits[-1:]
        self._all_ids.extend(ids)
        if not is_context_only:
            self.kept_ids.extend(ids)


# ---------------------------------------------------------------------- #
# KV-cache helpers that work across transformers versions
# ---------------------------------------------------------------------- #
def _cache_len(past) -> int:
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    return int(past[0][0].shape[2])  # legacy tuple-of-tuples cache


def _crop_cache(past, length: int):
    """Truncate a KV cache to its first ``length`` positions."""
    if hasattr(past, "crop"):
        extra = _cache_len(past) - length
        if extra > 0:
            past.crop(-extra)  # negative = "remove this many tokens" (non-deprecated form)
        return past
    return tuple((k[:, :, :length], v[:, :, :length]) for k, v in past)
