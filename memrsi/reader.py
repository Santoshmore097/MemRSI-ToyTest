"""Frozen read path used for *all* evaluation: retriever -> source-link resolution -> answer
agent -> judge. (Paper: frozen GME top-10 retriever, Qwen answer agent, Llama-3.3 judge; here
deterministic stand-ins so that the whole project runs on a laptop. The LLM-based versions are
defined as prompts in memrsi/llm.py.)"""
from __future__ import annotations
import heapq
import math
from typing import List
from .bank import MemoryBank, Entry, tokenize
from .text import RE_VAL, RE_Q_CUR, RE_Q_HIS, RE_Q_VIS


def retrieve(bank: MemoryBank, question: str, k: int) -> List[Entry]:
    q = tokenize(question)
    n = len(bank.entries)
    scored = []
    df = bank.df
    for e in bank.entries.values():
        inter = q & e.toks
        if inter:
            s = 0.0
            for t in inter:
                s += math.log(1.0 + (n + 1) / (df.get(t, 0) + 0.5))
            scored.append((s / math.sqrt(len(e.toks)), e.eid, e))
    return [e for _, _, e in heapq.nlargest(k, scored, key=lambda x: (x[0], x[1]))]


def _facts(text: str):
    return [(m.group(1).lower(), m.group(2).lower(), m.group(3).lower()) for m in RE_VAL.finditer(text)]


class AnswerAgent:
    """Frozen reader. Reads retrieved entries and, when `use_source_links`, the original dialogue
    rounds those entries point to (source-linked answering)."""

    def __init__(self, use_source_links: bool = True):
        self.use_source_links = use_source_links

    def _evidence(self, entries, turns):
        for e in entries:
            yield e.time, e.text, e
            if self.use_source_links:
                for tid in e.sources:
                    t = turns[tid]
                    yield t.time, t.text, e

    def __call__(self, qtext: str, entries: List[Entry], turns: dict) -> str:
        if m := RE_Q_CUR.search(qtext):
            return self._timeline(entries, turns, m.group(1).lower(), m.group(2).lower(), latest=True)
        if m := RE_Q_HIS.search(qtext):
            return self._timeline(entries, turns, m.group(1).lower(), m.group(2).lower(), latest=False)
        if m := RE_Q_VIS.search(qtext):
            name = tokenize(m.group(1))
            for e in entries:
                if not e.images:
                    continue
                blob = e.text
                if self.use_source_links:
                    blob += " " + " ".join(turns[t].text for t in e.sources)
                if name <= tokenize(blob):
                    return e.images[0]
            return "unknown"
        return "unknown"

    def _timeline(self, entries, turns, ent, attr, latest):
        cands = []
        for time, text, _ in self._evidence(entries, turns):
            for e_, a_, v_ in _facts(text):
                if e_ == ent and a_ == attr:
                    cands.append((time, v_))
        if not cands:
            return "unknown"
        return (max if latest else min)(cands, key=lambda x: x[0])[1]


def judge(pred: str, gold: str) -> float:
    """Token-F1 judge in [0,1] (stand-in for the 5-level LLM-judge rubric)."""
    p, g = pred.lower().split(), gold.lower().split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)
