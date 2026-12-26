"""Component 1a - Structured, source-linked Memory Bank  M_t = (State, History, Records)
with a deterministic, validating executor and a provenance log.

  State   S_t : currently valid knowledge per (entity, attribute); superseded in place
  History H_t : dated chain of events (keeps what State overwrites)
  Records R_t : atomic facts / instructions / visual observations, each linked to the
                session turn(s) it came from (source links) and optionally to an image

Every entry stores the op that created it; every applied op is appended to `bank.log`
together with the replaced text, so a wrong answer can be traced back to the decision
that caused it (provenance for self-improvement, paper Sec. 3.1)."""
from __future__ import annotations
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

LAYERS = ("state", "history", "record")
OPS = ("ADD", "UPDATE", "DELETE", "NOOP")
STOP = frozenset(
    "what is was the s which image shows originally a of and to in it belongs here photo about again "
    "today nothing new talked now actually correction as session shared still loves remember".split())


@lru_cache(maxsize=None)
def tokenize(text: str) -> frozenset:
    return frozenset(t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in STOP)


@dataclass(frozen=True)
class Entry:
    eid: int
    layer: str
    text: str
    time: Tuple[int, int]
    sources: Tuple[str, ...]
    images: Tuple[str, ...]
    key: Optional[Tuple[str, str]]
    version: int
    created_by: int          # op id
    session: int             # session in which the entry was (last) written
    toks: frozenset


@dataclass
class Op:
    op: str
    layer: str = "record"
    text: str = ""
    sources: Tuple[str, ...] = ()
    images: Tuple[str, ...] = ()
    key: Optional[Tuple[str, str]] = None
    target: Optional[int] = None
    time: Tuple[int, int] = (0, 0)
    unit: int = -1           # span (dialogue unit) that produced this op


class MemoryBank:
    def __init__(self, capacity: Optional[int] = None):
        self.entries: Dict[int, Entry] = {}
        self.df: Counter = Counter()
        self.next_eid = 0
        self.next_op = 0
        self.log: List[dict] = []
        self.capacity = capacity

    def copy(self) -> "MemoryBank":
        b = MemoryBank(self.capacity)
        b.entries = dict(self.entries)          # entries are immutable -> shallow copy is safe
        b.df = Counter(self.df)
        b.next_eid, b.next_op = self.next_eid, self.next_op
        b.log = list(self.log)
        return b

    # -- internal index maintenance -------------------------------------------------
    def _index(self, e: Entry, sign: int):
        for t in e.toks:
            self.df[t] += sign
            if self.df[t] <= 0:
                del self.df[t]

    def by_layer(self, layer: str) -> List[Entry]:
        return [e for e in self.entries.values() if e.layer == layer]

    def size_tokens(self) -> int:
        return sum(len(e.text.split()) for e in self.entries.values())

    def __len__(self):
        return len(self.entries)


class Executor:
    """Validates operation types, layers, targets and source references, then applies."""

    def apply(self, bank: MemoryBank, op: Op, turns: dict, session: int) -> Tuple[bool, str]:
        if op.op not in OPS:
            return False, "bad_op"
        if op.op == "NOOP":
            return True, "noop"
        if op.layer not in LAYERS:
            return False, "bad_layer"
        opid = bank.next_op
        if op.op == "ADD":
            if not op.text.strip():
                return False, "empty_text"
            if op.layer in ("state", "history") and op.key is None:
                return False, "missing_key"
            ok, why = self._check_sources(op, turns)
            if not ok:
                return False, why
            e = Entry(bank.next_eid, op.layer, op.text, op.time, tuple(op.sources), tuple(op.images),
                      op.key, 1, opid, session, tokenize(op.text))
            bank.entries[e.eid] = e
            bank.next_eid += 1
            bank._index(e, +1)
            bank.log.append(dict(op_id=opid, op="ADD", eid=e.eid, unit=op.unit, session=session, before=None))
            if bank.capacity and len(bank.entries) > bank.capacity:       # FIFO baseline support
                old = bank.entries[min(bank.entries)]
                bank._index(old, -1)
                del bank.entries[old.eid]
        else:
            tgt = bank.entries.get(op.target) if op.target is not None else None
            if tgt is None:
                return False, "missing_target"
            if tgt.layer != op.layer:
                return False, "layer_mismatch"
            if op.op == "DELETE":
                bank._index(tgt, -1)
                del bank.entries[tgt.eid]
                bank.log.append(dict(op_id=opid, op="DELETE", eid=tgt.eid, unit=op.unit, session=session,
                                     before=tgt.text))
            else:  # UPDATE: supersede in place, keep version counter and the replaced text in the log
                if not op.text.strip():
                    return False, "empty_text"
                ok, why = self._check_sources(op, turns)
                if not ok:
                    return False, why
                new = replace(tgt, text=op.text, time=op.time, sources=tuple(op.sources),
                              images=tuple(op.images) if op.images else tgt.images,
                              version=tgt.version + 1, created_by=opid, session=session,
                              toks=tokenize(op.text))
                bank._index(tgt, -1)
                bank.entries[tgt.eid] = new
                bank._index(new, +1)
                bank.log.append(dict(op_id=opid, op="UPDATE", eid=tgt.eid, unit=op.unit, session=session,
                                     before=tgt.text))
        bank.next_op += 1
        return True, "ok"

    @staticmethod
    def _check_sources(op: Op, turns: dict) -> Tuple[bool, str]:
        if not op.sources:
            return False, "no_source"
        avail_imgs = set()
        for tid in op.sources:
            t = turns.get(tid)
            if t is None:
                return False, "unknown_source"
            if t.image:
                avail_imgs.add(t.image)
        for im in op.images:
            if im not in avail_imgs:
                return False, "image_not_in_source"
        return True, "ok"
