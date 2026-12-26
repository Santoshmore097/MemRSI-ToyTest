"""Memory manager policies.

TabularManager is a *compact, exactly-differentiable stand-in for the LLM manager pi_theta*: it
perceives each turn from its text (text.perceive), and chooses per-unit memory operations with one
softmax head per decision (record / state / history / old-record). It lets the full MemRSI loop
(SFT -> SC-GRPO -> recursive harness evolution) run end-to-end on CPU in minutes. The LLM manager
(memrsi/llm.py) plugs into the same environment through raw operation batches."""
from __future__ import annotations
import json
from typing import Dict, List
import numpy as np

from .actions import HEADS, KINDS, UnitDecision, valid_options
from .text import perceive


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class TabularManager:
    def __init__(self, theta=None):
        self.theta = theta or {h: np.zeros((len(KINDS), len(o))) for h, o in HEADS.items()}

    def clone(self) -> "TabularManager":
        return TabularManager({h: t.copy() for h, t in self.theta.items()})

    def probs(self, head, k):
        return softmax(self.theta[head][k])

    def decide_session(self, session, rng=None, greedy=True) -> List[UnitDecision]:
        out = []
        for u, turn in enumerate(session.turns):
            kind = perceive(turn).kind
            k = KINDS.index(kind)
            dec, lp = {}, {}
            for h in HEADS:
                p = self.probs(h, k)
                a = int(np.argmax(p)) if greedy else int(rng.choice(len(p), p=p))
                dec[h], lp[h] = a, float(np.log(p[a]))
            out.append(UnitDecision(u, turn.tid, kind, dec, lp))
        return out

    def save(self, path):
        json.dump({h: t.tolist() for h, t in self.theta.items()}, open(path, "w"))

    @staticmethod
    def load(path):
        return TabularManager({h: np.array(t) for h, t in json.load(open(path)).items()})

    def describe(self) -> str:
        rows = []
        for k, kind in enumerate(KINDS):
            parts = [f"{h}={HEADS[h][int(np.argmax(self.theta[h][k]))]}" for h in HEADS]
            rows.append(f"{kind:<10} " + "  ".join(parts))
        return "\n".join(rows)


class FixedRuleManager:
    """Hand-written / oracle managers: decisions given by a kind -> {head: option-name} table."""

    def __init__(self, rules: Dict[str, Dict[str, str]], name="rule"):
        self.rules, self.name = rules, name

    def decide_session(self, session, rng=None, greedy=True):
        out = []
        for u, turn in enumerate(session.turns):
            kind = perceive(turn).kind
            r = self.rules[kind]
            out.append(UnitDecision(u, turn.tid, kind, {h: HEADS[h].index(r.get(h, HEADS[h][0])) for h in HEADS}))
        return out


def _rules(**per_kind):
    base = {k: {} for k in KINDS}
    base.update(per_kind)
    return base


# What a careful prompt-engineered manager would do (paper's manager prompt: preserve history, UPDATE
# only for corrections, ADD for transitions, skip chatter) -- but it describes images only as text.
HEURISTIC = FixedRuleManager(_rules(
    fact={"record": "FULL", "state": "SET", "history": "ADD"},
    transition={"record": "FULL", "state": "SET", "history": "ADD", "old": "KEEP"},
    correction={"record": "FULL", "state": "SET", "history": "ADD", "old": "UPDATE"},
    chatter={"record": "NOOP"}, visual={"record": "FULL"}, recall={"record": "NOOP"}), "heuristic")

ORACLE = FixedRuleManager(_rules(
    fact={"record": "FULL", "state": "SET", "history": "ADD"},
    transition={"record": "FULL", "state": "SET", "history": "ADD", "old": "KEEP"},
    correction={"record": "FULL", "state": "SET", "history": "ADD", "old": "UPDATE"},
    chatter={"record": "NOOP"}, visual={"record": "VISUAL_NAMED"}, recall={"record": "NOOP"}), "oracle")

STORE_ALL = FixedRuleManager(_rules(**{k: {"record": "FULL"} for k in KINDS}), "store_all")
