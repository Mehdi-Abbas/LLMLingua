"""
Unit tests for the reproduction.  They use GPT-2 small on CPU (~500 MB,
downloaded once) and take about a minute.

    python -m pytest tests -q
"""

import math

import pytest
import torch

from llmlingua_repro import LLMLingua, LLMLinguaConfig, SmallLM
from llmlingua_repro import baselines as B
from llmlingua_repro.budget_controller import demo_compression_rate, select_demonstrations
from llmlingua_repro.gsm8k import INSTRUCTION, extract_answer, format_question, gold_answer, is_correct, load_demonstrations
from llmlingua_repro.itpc import compress_component

QUESTION = format_question(
    "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
    "muffins for her friends every day with four. She sells the remainder at the farmers' market "
    "daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?"
)


@pytest.fixture(scope="module")
def lm():
    return SmallLM("gpt2", device="cpu")


@pytest.fixture(scope="module")
def demos():
    return load_demonstrations()


# --------------------------------------------------------------------- #
# Small LM / KV cache
# --------------------------------------------------------------------- #
def test_prefix_scoring_matches_full_forward(lm):
    """Scoring with the cached compressed prefix must equal a fresh forward pass."""
    prefix = lm.encode("The quick brown fox jumps over the lazy dog.")
    seg = lm.encode(" Then it ran into the forest and disappeared.")
    st = lm.new_prefix()
    st.append(prefix)
    cached = st.score(seg)

    ids = torch.tensor([[lm.bos_id] + prefix + seg])
    with torch.no_grad():
        logits = lm.model(ids).logits[0].float()
    ref = torch.nn.functional.cross_entropy(logits[len(prefix) : -1], ids[0, len(prefix) + 1 :], reduction="none")
    assert torch.allclose(torch.tensor(cached), ref, atol=1e-3)
    # scoring must not change the prefix
    assert st.score(seg) == pytest.approx(cached, abs=1e-4)


def test_token_losses_sliding_window(lm, demos):
    """Long inputs (> 1024 GPT-2 positions) are handled with a sliding window."""
    ids = lm.encode("\n\n".join(demos))
    assert len(ids) > lm.max_context
    losses = lm.token_losses(ids)
    assert len(losses) == len(ids) and all(math.isfinite(x) for x in losses)


# --------------------------------------------------------------------- #
# Budget controller (Algorithm 1)
# --------------------------------------------------------------------- #
def test_eq2_demo_rate():
    # tau*L = 500, instruction 10 tokens, question 50 tokens, demos 2000
    r = demo_compression_rate(500, 10, 2000, 50, 0.85, 0.9)
    assert r == pytest.approx((500 - (8.5 + 45)) / 2000)


def test_selection_respects_budget_and_keeps_one():
    lengths = [300, 200, 250, 400]
    ranking = [3, 1, 0, 2]
    assert select_demonstrations(ranking, lengths, 650) == [1, 3]  # 400 + 200 fits, + 300 would not
    assert select_demonstrations(ranking, lengths, 100) == [3]     # nothing fits -> best one is forced


# --------------------------------------------------------------------- #
# ITPC (Algorithm 2)
# --------------------------------------------------------------------- #
def test_itpc_hits_rate(lm, demos):
    ids = lm.encode(demos[0])
    st = lm.new_prefix()
    kept = compress_component(st, ids, 0.3, segment_size=100)
    assert abs(len(kept) - round(0.3 * len(ids))) <= 1
    # kept tokens keep their original order (they form a subsequence)
    it = iter(ids)
    assert all(t in it for t in kept)


def test_itpc_extremes(lm):
    ids = lm.encode("one two three four five six seven")
    assert compress_component(lm.new_prefix(), ids, 1.0) == ids
    assert compress_component(lm.new_prefix(), ids, 0.0) == []


@pytest.mark.parametrize("ratio", [5, 20])
def test_end_to_end_ratio(lm, demos, ratio):
    comp = LLMLingua(lm)
    l_ctx = lm.count_tokens(INSTRUCTION + "\n\n" + "\n\n".join(demos))
    lq = lm.count_tokens(QUESTION)
    plan = comp.prepare(INSTRUCTION, demos, l_ctx / ratio + lq, lq)
    achieved = plan.origin_ctx_tokens / plan.compressed_ctx_tokens
    assert ratio * 0.8 <= achieved <= ratio * 1.3
    res = comp.compress_question(plan, QUESTION)
    assert res.compressed_prompt.endswith(res.question)


@pytest.mark.parametrize(
    "cfg",
    [dict(iterative=False), dict(use_budget_controller=False), dict(dynamic_ratio=False), dict(ranking="random")],
)
def test_ablations_run(lm, demos, cfg):
    res = LLMLingua(lm, LLMLinguaConfig(**cfg)).compress(INSTRUCTION, demos, QUESTION, rate=0.2)
    assert 0 < res.compressed_tokens < res.origin_tokens


def test_no_dynamic_ratio_compresses_question(lm, demos):
    res = LLMLingua(lm, LLMLinguaConfig(dynamic_ratio=False)).compress(INSTRUCTION, demos, QUESTION, rate=0.2)
    assert len(res.question) < len(QUESTION)


@pytest.mark.parametrize("cfg", [dict(use_budget_controller=False), dict(dynamic_ratio=False), dict()])
def test_keep_question_keeps_question_and_budget(lm, demos, cfg):
    """keep_question leaves the question untouched in every mode, and the
    instruction + demonstrations absorb the budget, so the total stays on target."""
    plain = LLMLingua(lm, LLMLinguaConfig(**cfg)).compress(INSTRUCTION, demos, QUESTION, rate=0.2)
    kept = LLMLingua(lm, LLMLinguaConfig(keep_question=True, **cfg)).compress(INSTRUCTION, demos, QUESTION, rate=0.2)
    assert kept.question == QUESTION
    assert abs(kept.compressed_tokens - plain.compressed_tokens) <= 0.05 * plain.compressed_tokens + 3


# --------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------- #
def test_baselines_budget(lm, demos):
    budget = 150
    for ctx in (
        B.sentence_selection(lm, INSTRUCTION, demos, budget),
        B.sentence_selection(lm, INSTRUCTION, demos, budget, order="random"),
        B.selective_context(lm, INSTRUCTION, demos, budget, unit="word")[0],
        B.random_tokens(lm, INSTRUCTION, demos, budget),
    ):
        assert lm.count_tokens(ctx) <= budget * 1.15


def test_remove_stopwords():
    out = B.remove_stopwords("He sold these boxes for 5 * $3 = $15\nThe answer is 15")
    assert "these" not in out.split() and "$15" in out and "\n" in out


# --------------------------------------------------------------------- #
# GSM8K scoring
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "gen,expected",
    [
        ("16 - 3 - 4 = 9 eggs. 9 * 2 = 18\nThe answer is 18", "18"),
        ("So she makes $18 per day.\nThe answer is $1,800.", "1800"),
        ("Therefore the final answer is \\boxed{42}.", "42"),
        ("... = 7\nThe answer is 7\n\nQuestion: next one ... 99", "7"),
        ("no numbers here", None),
    ],
)
def test_extract_answer(gen, expected):
    assert extract_answer(gen) == expected


def test_gold_and_match():
    assert gold_answer("blah\n#### 1,234") == "1234"
    assert is_correct("18.0", "18") and not is_correct("17", "18")


# --------------------------------------------------------------------- #
# Regressions / extension
# --------------------------------------------------------------------- #
def test_plan_summary_is_json_and_does_not_copy_model(lm, demos):
    import json

    plan = LLMLingua(lm).prepare(INSTRUCTION, demos, 300, 60)
    d = plan.summary()
    assert "state" not in d and "trace" not in d
    json.dumps(d)  # must be serialisable


def test_question_aware_ranking(lm):
    from llmlingua_repro.budget_controller import rank_demonstrations

    blocks = ["The cat sat on the mat.", "Disk /data/disk7 on datanode 10.0.0.1 is nearly full.", "It rained all day."]
    order, scores = rank_demonstrations(lm, blocks, "question", question="Which disk is nearly full?")
    assert sorted(order) == [0, 1, 2] and order[0] == 1
