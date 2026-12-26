"""Action space of the memory manager. One dialogue turn = one *unit* (= one credit span).
A unit decision is a choice per head; heads compile into ADD / UPDATE / DELETE / NOOP operations
on the three memory layers (see env.compile_unit)."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict

KINDS = ["fact", "transition", "correction", "chatter", "visual", "recall"]
HEADS: Dict[str, list] = {
    "record":  ["NOOP", "FULL", "COMPRESSED", "VISUAL_NAMED", "VISUAL_GENERIC"],
    "state":   ["NONE", "SET"],
    "history": ["NONE", "ADD"],
    "old":     ["KEEP", "DELETE", "UPDATE"],
}
FACT_LIKE = ("fact", "transition", "correction")


def valid_options(head: str, kind: str):
    """Options that compile to executable operations for this kind of unit."""
    if head == "record":
        return {"NOOP", "FULL", "COMPRESSED"} | ({"VISUAL_NAMED", "VISUAL_GENERIC"} if kind == "visual" else set())
    if head in ("state", "history"):
        return set(HEADS[head]) if kind in FACT_LIKE else {"NONE"}
    if head == "old":
        return set(HEADS[head]) if kind in ("transition", "correction") else {"KEEP"}
    raise KeyError(head)


@dataclass
class UnitDecision:
    unit: int
    tid: str
    kind: str
    dec: Dict[str, int]                    # head -> option index
    logp: Dict[str, float] = field(default_factory=dict)   # log-prob at sampling time (for GRPO ratio)

    def names(self):
        return {h: HEADS[h][i] for h, i in self.dec.items()}

    def has_effect(self) -> bool:
        n = self.names()
        return n["record"] != "NOOP" or n["state"] != "NONE" or n["history"] != "NONE" or n["old"] != "KEEP"

    def changes_state(self) -> bool:
        n = self.names()
        return n["state"] == "SET" or n["old"] != "KEEP"
