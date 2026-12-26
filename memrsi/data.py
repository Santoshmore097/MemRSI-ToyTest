"""Synthetic multi-session, multimodal conversations with delayed dependencies.

Design mirrors the situations the paper analyses:
  * facts that are later *transitioned* (both values true at different times)
    or *corrected* (old claim wrong) -> State / History / Records matter;
  * chatter about an existing (entity, attribute) that can crowd out evidence;
  * images shared in one session and only *asked about* after a later recall
    turn -> the value of a good write shows up sessions later (delayed credit).
Questions are assigned to the session where their LAST supporting clue appears
and are never shown to the manager."""
from __future__ import annotations
import random
from typing import List
from .schema import Conversation, Question, Session, Turn
from . import text as T

ENTITIES = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi", "ivan", "judy"]
ATTRS = ["car", "pet", "city", "job", "phone", "hobby", "drink", "sport"]
VALUES = ("red blue green paris rome tokyo doctor chef cat dog piano chess nokia pixel tesla honda "
          "tea coffee tennis golf lima oslo cairo nurse pilot owl fox harp judo kenya wolf mango "
          "sushi opera delhi baker lemur zebra cello rugby").split()
ADJ = ["striped", "tiny", "antique", "golden", "wooden", "glass", "crimson", "woolen"]
NOUN = ["kettle", "lamp", "vase", "bicycle", "clock", "teapot", "mirror", "guitar"]


def _choice(rng, options):
    total = sum(w for _, w in options)
    x = rng.random() * total
    for k, w in options:
        x -= w
        if x <= 0:
            return k
    return options[-1][0]


def generate_conversation(cid: str, rng: random.Random, n_sessions: int = 8,
                          units=(5, 7), p_immediate_visual: float = 0.0) -> Conversation:
    ents = rng.sample(ENTITIES, 5)
    world, images, used_names = {}, {}, set()
    sessions, questions = [], []

    for s in range(n_sessions):
        turns, changed = [], set()
        for _ in range(rng.randint(*units)):
            idx = len(turns)
            tid = f"{cid}s{s}t{idx}"
            free = [(e, a) for e in ents for a in ATTRS if (e, a) not in world]
            changeable = [k for k, v in world.items()
                          if k not in changed and len(v["values"]) < 3 and v["sessions"][-1] < s]
            pending = [i for i, m in images.items() if m["recall"] is None and m["s"] < s]
            opts = []
            if free:
                opts.append(("fact", 0.34 if s > 0 else 0.7))
            if changeable:
                opts += [("transition", 0.16), ("correction", 0.07)]
            if world:
                opts.append(("chatter", 0.17))
            if s < n_sessions - 1:
                opts.append(("visual", 0.12))
            if pending:
                opts.append(("recall", 0.16))
            kind = _choice(rng, opts)

            if kind == "fact":
                key = rng.choice(free)
                v = rng.choice(VALUES)
                world[key] = dict(values=[v], sessions=[s], tids=[tid], kinds=["fact"])
                turns.append(Turn(tid, s, idx, T.t_fact(*key, v)))
            elif kind in ("transition", "correction"):
                key = rng.choice(changeable)
                v = rng.choice([x for x in VALUES if x not in world[key]["values"]])
                w = world[key]
                w["values"].append(v); w["sessions"].append(s); w["tids"].append(tid); w["kinds"].append(kind)
                changed.add(key)
                txt = T.t_transition(*key, v) if kind == "transition" else T.t_correction(*key, v)
                turns.append(Turn(tid, s, idx, txt))
            elif kind == "chatter":
                key = rng.choice(list(world))
                turns.append(Turn(tid, s, idx, T.t_chatter(*key)))
            elif kind == "visual":
                name = None
                for _ in range(20):
                    cand = f"{rng.choice(ADJ)} {rng.choice(NOUN)}"
                    if cand not in used_names:
                        name = cand; break
                if name is None:
                    turns.append(Turn(tid, s, idx, T.t_chatter(*rng.choice(list(world)))))
                    continue
                used_names.add(name)
                img = f"img_{cid}_{len(images)}"
                e = rng.choice(ents)
                images[img] = dict(name=name, entity=e, s=s, tid=tid, recall=None)
                turns.append(Turn(tid, s, idx, T.t_visual(name, e), image=img))
                if rng.random() < p_immediate_visual:
                    questions.append(Question(f"{cid}q{len(questions)}", "visual", T.q_visual(name), img, s, (tid,)))
            elif kind == "recall":
                img = rng.choice(pending)
                m = images[img]
                m["recall"] = tid
                turns.append(Turn(tid, s, idx, T.t_recall(m["name"], m["entity"])))
                questions.append(Question(f"{cid}q{len(questions)}", "visual", T.q_visual(m["name"]), img, s,
                                          (m["tid"], tid)))
        sessions.append(Session(s, turns))

    for key, w in world.items():
        questions.append(Question(f"{cid}q{len(questions)}", "current", T.q_current(*key), w["values"][-1],
                                  w["sessions"][-1], (w["tids"][-1],)))
        if "transition" in w["kinds"] and "correction" not in w["kinds"]:
            j = max(i for i, k in enumerate(w["kinds"]) if k == "transition")
            questions.append(Question(f"{cid}q{len(questions)}", "history", T.q_history(*key), w["values"][0],
                                      w["sessions"][j], (w["tids"][0], w["tids"][j])))
    return Conversation(cid, sessions, questions)


def make_split(prefix: str, n: int, seed: int, **kw) -> List[Conversation]:
    rng = random.Random(seed)
    return [generate_conversation(f"{prefix}{i}", rng, **kw) for i in range(n)]
