"""Surface templates shared by the data generator, the perception step of the
manager, and the frozen answer agent. Everything the manager / reader knows
about a turn it must recover from the *text* via these patterns."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Optional


def t_fact(e, a, v): return f"{e}'s {a} is {v}."
def t_transition(e, a, v): return f"{e}'s {a} is now {v}."
def t_correction(e, a, v): return f"Correction: {e}'s {a} is actually {v}."
def t_chatter(e, a): return f"{e} talked about {a} again today, nothing new."
def t_visual(name, e): return f"Here is a photo of the {name}. It belongs to {e}."
def t_recall(name, e): return f"Remember the {name} photo? {e} still loves it."
def q_current(e, a): return f"What is {e}'s {a}?"
def q_history(e, a): return f"What was {e}'s {a} originally?"
def q_visual(name): return f"Which image shows the {name}?"


RE_VAL = re.compile(r"(\w+)'s (\w+) is (?:now |actually )?(\w+)", re.I)
RE_CORR = re.compile(r"correction: (\w+)'s (\w+) is actually (\w+)", re.I)
RE_TRANS = re.compile(r"(\w+)'s (\w+) is now (\w+)", re.I)
RE_CHAT = re.compile(r"(\w+) talked about (\w+) again", re.I)
RE_VIS = re.compile(r"photo of the (.+?)\. It belongs to (\w+)", re.I)
RE_REC = re.compile(r"Remember the (.+?) photo\? (\w+)", re.I)
RE_Q_CUR = re.compile(r"What is (\w+)'s (\w+)\?", re.I)
RE_Q_HIS = re.compile(r"What was (\w+)'s (\w+) originally\?", re.I)
RE_Q_VIS = re.compile(r"Which image shows the (.+?)\?", re.I)


@dataclass(frozen=True)
class UnitView:
    kind: str                 # fact|transition|correction|chatter|visual|recall
    entity: str = ""
    attr: str = ""
    value: str = ""
    name: str = ""
    image: Optional[str] = None


_CACHE = {}


def perceive(turn) -> UnitView:
    """What the manager 'sees' in one dialogue turn (text only, no gold labels)."""
    hit = _CACHE.get(turn.tid)
    if hit is not None and hit[0] == turn.text:
        return hit[1]
    t = turn.text
    v = None
    if turn.image and (m := RE_VIS.search(t)):
        v = UnitView("visual", entity=m.group(2).lower(), name=m.group(1).lower(), image=turn.image)
    elif m := RE_REC.search(t):
        v = UnitView("recall", entity=m.group(2).lower(), name=m.group(1).lower())
    elif m := RE_CORR.search(t):
        v = UnitView("correction", m.group(1).lower(), m.group(2).lower(), m.group(3).lower())
    elif m := RE_TRANS.search(t):
        v = UnitView("transition", m.group(1).lower(), m.group(2).lower(), m.group(3).lower())
    elif m := RE_CHAT.search(t):
        v = UnitView("chatter", entity=m.group(1).lower(), attr=m.group(2).lower())
    elif m := RE_VAL.search(t):
        v = UnitView("fact", m.group(1).lower(), m.group(2).lower(), m.group(3).lower())
    else:
        v = UnitView("chatter")
    _CACHE[turn.tid] = (turn.text, v)
    return v
