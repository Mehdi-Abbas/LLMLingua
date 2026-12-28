"""
synthetic_logs.py
=================

A small, fully reproducible benchmark for the **extension** promised in our
proposal: does LLMLingua carry over to *highly redundant, unstructured* text
such as machine logs?

Each sample is an HDFS-style log (the line templates follow the public
LogHub HDFS dataset, Zhu et al. 2023) made of many routine INFO lines.
Three "needle" anomalies are hidden among them:

* ``ERROR ... Checksum error in block blk_<id> at offset <n>``
* ``WARN ... Got exception while serving blk_<id> to /<ip>``
* ``WARN ... Disk /data/<d> on datanode <ip> is nearly full (<pct>% used)``

and one question asks for a specific value of one needle.  Because the
answer is a short exact string, we can measure two things:

1. **retention** (target-free): does the answer string survive compression
   verbatim (strict), and does its core value survive once spaces are
   ignored (relaxed)?  This needs only the small LM.
2. **QA accuracy**: does the target LLM answer correctly from the
   compressed log?

Why it is interesting: routine log lines repeat a handful of templates, so
the template words are very predictable (low surprisal) and get dropped,
which is good.  But every line also carries random IDs, IPs and sizes that
are high-surprisal *noise*.  LLMLingua's perplexity criterion is
question-agnostic, so it cannot tell the one important random ID from the
hundred unimportant ones.  This probes the limits of the paper's core
assumption ("high perplexity = important").
"""

from __future__ import annotations

import random
from typing import Dict, List

ROUTINE = [
    "INFO dfs.DataNode$PacketResponder: PacketResponder {n} for block blk_{blk} terminating",
    "INFO dfs.DataNode$PacketResponder: Received block blk_{blk} of size {size} from /{ip}",
    "INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: blockMap updated: {ip}:50010 is added to blk_{blk} size {size}",
    "INFO dfs.DataNode$DataXceiver: Receiving block blk_{blk} src: /{ip}:{port} dest: /{ip2}:50010",
    "INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/_task_{task}_m_{part}_0/part-{part}. blk_{blk}",
]

NEEDLES = {
    "checksum": (
        "ERROR dfs.DataNode: Checksum error in block blk_{blk} at offset {off}",
        [("Which block reported a checksum error?", "blk_{blk}", "{blk_digits}"),
         ("At what byte offset did the checksum error occur?", "{off}", "{off}")],
    ),
    "exception": (
        "WARN dfs.DataNode$DataXceiver: Got exception while serving blk_{blk} to /{ip}",
        [("Which block was being served when the exception occurred?", "blk_{blk}", "{blk_digits}"),
         ("To which IP address was the block being served when the exception occurred?", "{ip}", "{ip}")],
    ),
    "disk": (
        "WARN dfs.FSNamesystem: Disk /data/{disk} on datanode {ip} is nearly full ({pct}% used)",
        [("Which disk is nearly full?", "/data/{disk}", "{disk}"),
         ("What percentage of the nearly full disk is used?", "{pct}%", "{pct}")],
    ),
}


def _fields(rng: random.Random) -> Dict[str, str]:
    ip = lambda: f"10.251.{rng.randint(0, 255)}.{rng.randint(1, 254)}"
    blk = rng.choice([-1, 1]) * rng.randint(10**17, 10**19 - 1)
    return {
        "n": str(rng.randint(0, 2)),
        "blk": str(blk), "blk_digits": str(abs(blk)),
        "size": str(rng.choice([67108864, rng.randint(1000, 99999999)])),
        "ip": ip(), "ip2": ip(),
        "port": str(rng.randint(30000, 60000)),
        "task": f"200811{rng.randint(10, 30)}{rng.randint(1000, 2359)}_{rng.randint(1, 9999):04d}",
        "part": f"{rng.randint(0, 2000):05d}",
        "off": str(rng.randint(1, 67108863)),
        "disk": f"disk{rng.randint(1, 12)}",
        "pct": str(rng.randint(91, 99)),
    }


def make_sample(seed: int, n_lines: int = 60, block_lines: int = 5) -> Dict:
    """One log + question.  The log is returned as blocks of ``block_lines``
    lines; the budget controller treats blocks like demonstrations."""
    rng = random.Random(seed)
    t = rng.randint(0, 40000)
    lines = []
    for _ in range(n_lines):
        t += rng.randint(0, 3)
        ts = f"0811{rng.randint(9, 11):02d} {t // 3600 % 24:02d}{t // 60 % 60:02d}{t % 60:02d} {rng.randint(1, 35000)}"
        lines.append(ts + " " + rng.choice(ROUTINE).format(**_fields(rng)))
    kinds = list(NEEDLES)
    positions = rng.sample(range(5, n_lines), len(kinds))  # avoid the very first lines
    answers = {}
    for kind, pos in zip(kinds, positions):
        f = _fields(rng)
        tmpl, qas = NEEDLES[kind]
        ts = lines[pos].split(" INFO")[0]
        lines[pos] = ts + " " + tmpl.format(**f)
        answers[kind] = (f, qas)
    kind = rng.choice(kinds)
    f, qas = answers[kind]
    q, a, core = rng.choice(qas)
    blocks = ["\n".join(lines[i : i + block_lines]) for i in range(0, n_lines, block_lines)]
    # ``answer`` is the exact string; ``answer_core`` the essential value without
    # decoration (e.g. the digits of a block id without "blk_"), used for a
    # relaxed retention metric because token-level compression often drops
    # prefixes and punctuation while keeping the informative digits.
    return {"idx": seed, "blocks": blocks, "question": q, "answer": a.format(**f),
            "answer_core": core.format(**f), "needle": kind, "needle_line": positions[kinds.index(kind)]}


def make_dataset(n: int = 100, seed: int = 1234, **kw) -> List[Dict]:
    return [make_sample(seed + i, **kw) for i in range(n)]


INSTRUCTION = "Read the following system log and answer the question about it."
QUESTION_TEMPLATE = "Question: {question}\nAnswer with the exact value from the log only."
