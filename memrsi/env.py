"""Component 1b - the Stateful Multimodal Memory Environment.

manager --(unit decisions)--> compile_unit --> validated ops --> Executor --> MemoryBank
question --> frozen retriever --> source-link resolution --> frozen answer agent --> judge score

M_t = Execute(M_{t-1}, a_t)           (paper Eq. 2)
Score(q, M_T)                          (paper Eq. 3)"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

from .actions import HEADS, FACT_LIKE, UnitDecision
from .bank import Executor, MemoryBank, Op
from .reader import AnswerAgent, judge, retrieve
from .schema import Conversation, Question
from . import text as T

_EXEC = Executor()


@dataclass
class WriteReport:
    applied: List[Tuple[int, str]] = field(default_factory=list)
    rejected: List[Tuple[int, str]] = field(default_factory=list)   # (unit, reason)


@dataclass
class QAResult:
    question: Question
    pred: str
    score: float
    retrieved: Tuple[int, ...]


def compile_unit(view, turn, dec: UnitDecision, bank: MemoryBank, use_layers=True, prev_tid=None) -> List[Op]:
    n = dec.names()
    kind, e, a, v = view.kind, view.entity, view.attr, view.value
    fact_like = kind in FACT_LIKE
    key = (e, a) if fact_like else None
    src = (turn.tid,) + ((prev_tid,) if prev_tid else ())
    time, u = turn.time, dec.unit
    ops: List[Op] = []

    # --- old-record handling first (so a DELETE never hits the record added by this unit) ---
    if n["old"] != "KEEP":
        if kind not in ("transition", "correction"):
            ops.append(Op(n["old"], "record", unit=u))          # invalid by construction -> rejected
        else:
            tg = [x.eid for x in bank.entries.values() if x.layer == "record" and x.key == key]
            for t in tg:
                if n["old"] == "DELETE":
                    ops.append(Op("DELETE", "record", target=t, unit=u))
                else:
                    ops.append(Op("UPDATE", "record", T.t_fact(e, a, v), (turn.tid,), (), key, t, time, u))

    # --- record layer ---
    r = n["record"]
    if r == "FULL":
        txt = turn.text if kind != "visual" else f"{e} shared a photo of the {view.name}."
        ops.append(Op("ADD", "record", txt, src, (), key, None, time, u))
    elif r == "COMPRESSED":
        txt = {"visual": f"{e} shared a photo.", "recall": f"{e} remembered a photo."}.get(kind, f"{e} {a}")
        ops.append(Op("ADD", "record", txt, src, (), key, None, time, u))
    elif r in ("VISUAL_NAMED", "VISUAL_GENERIC"):
        if kind == "visual":
            txt = (f"{e} image {view.image} of the {view.name}." if r == "VISUAL_NAMED"
                   else f"{e} image {view.image} photo shared.")
            ops.append(Op("ADD", "record", txt, src, (view.image,), None, None, time, u))
        else:
            ops.append(Op("ADD", "record", "photo", src, ("img_missing",), None, None, time, u))  # invalid

    # --- State / History layers ---
    if use_layers:
        if n["state"] == "SET":
            if fact_like:
                ex = [x for x in bank.entries.values() if x.layer == "state" and x.key == key]
                if ex:
                    ops.append(Op("UPDATE", "state", T.t_fact(e, a, v), (turn.tid,), (), key, ex[0].eid, time, u))
                else:
                    ops.append(Op("ADD", "state", T.t_fact(e, a, v), (turn.tid,), (), key, None, time, u))
            else:
                ops.append(Op("ADD", "state", "", (), (), None, None, time, u))      # invalid
        if n["history"] == "ADD":
            if fact_like:
                ops.append(Op("ADD", "history", f"{e}'s {a} is {v} as of session {turn.session}.",
                              (turn.tid,), (), key, None, time, u))
            else:
                ops.append(Op("ADD", "history", "", (), (), None, None, time, u))     # invalid
    return ops


class MemoryEnv:
    def __init__(self, k: int = 4, use_source_links: bool = True, extra_links: bool = False,
                 use_layers: bool = True, capacity=None):
        self.k, self.extra_links, self.use_layers, self.capacity = k, extra_links, use_layers, capacity
        self.agent = AnswerAgent(use_source_links)

    def new_bank(self) -> MemoryBank:
        return MemoryBank(self.capacity)

    # ---- write path -------------------------------------------------------------------
    def write_session(self, bank: MemoryBank, conv: Conversation, s: int, decisions: List[UnitDecision],
                      drop=frozenset()) -> WriteReport:
        from .text import perceive
        rep = WriteReport()
        turns = conv.sessions[s].turns
        for d in decisions:
            if d.unit in drop:
                continue
            turn = turns[d.unit]
            prev = turns[d.unit - 1].tid if (self.extra_links and d.unit > 0) else None
            for op in compile_unit(perceive(turn), turn, d, bank, self.use_layers, prev):
                ok, why = _EXEC.apply(bank, op, conv.turns, s)
                (rep.applied if ok else rep.rejected).append((d.unit, why))
        return rep

    def write_ops(self, bank, conv, s, ops: List[Op]) -> WriteReport:
        """Apply a raw operation batch (used by the LLM manager path)."""
        rep = WriteReport()
        for op in ops:
            ok, why = _EXEC.apply(bank, op, conv.turns, s)
            (rep.applied if ok else rep.rejected).append((op.unit, why))
        return rep

    # ---- read path --------------------------------------------------------------------
    def answer(self, bank: MemoryBank, conv: Conversation, q: Question) -> QAResult:
        ents = retrieve(bank, q.text, self.k)
        pred = self.agent(q.text, ents, conv.turns)
        return QAResult(q, pred, judge(pred, q.answer), tuple(e.eid for e in ents))

    def score(self, bank: MemoryBank, conv: Conversation, qs) -> Tuple[float, List[QAResult]]:
        if not qs:
            return 0.0, []
        res = [self.answer(bank, conv, q) for q in qs]
        return float(np.mean([r.score for r in res])), res

    def run_conversation(self, manager, conv: Conversation, rng=None, greedy=True):
        """Write all sessions with `manager`; returns the final bank and per-session decisions."""
        bank, all_dec, rej = self.new_bank(), [], 0
        for s, sess in enumerate(conv.sessions):
            dec = manager.decide_session(sess, rng, greedy)
            rej += len(self.write_session(bank, conv, s, dec).rejected)
            all_dec.append(dec)
        return bank, all_dec, rej
