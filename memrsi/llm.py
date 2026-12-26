"""Bridge to a real LLM memory manager (paper setting). Nothing here needs a GPU:

  * prompts (manager / revision proposer / answer agent / judge) condensed from the paper's Appendix E
  * render_manager_prompt  : session + view of the current bank -> prompt
  * parse_transaction      : model JSON -> validated Op list (the same Executor as everywhere else)
  * LLMManager             : wraps any `generate(prompt, n, temperature) -> list[str]` callable
  * sc_grpo_groups         : backend-agnostic SC-GRPO group collection -> (prompt, completion, advantage)
                             records you can hand to TRL / verl / OpenRLHF
  * export_sft_jsonl       : environment-generated SFT data (teacher decisions compiled to transactions)

The tabular manager in policy.py is a stand-in for pi_theta; this module is how you swap in a real one.
NOTE: the LLM path is exercised in tests with a mock `generate`; it has not been run against a hosted model."""
from __future__ import annotations
import json
from typing import Callable, Dict, List, Sequence
import numpy as np

from .bank import MemoryBank, Op
from .env import MemoryEnv, compile_unit
from .text import perceive

MANAGER_PROMPT = """You are the memory manager of a multimodal long-term conversation memory system.
Produce the memory operations justified by the new session.

Priorities, in order
- Preserve useful information faithfully. Never destroy meaningful historical evidence.
- Store each independently useful fact, event, decision or state transition as a fine-grained atomic record.
- Keep entity identity consistent across sessions; represent corrections and state transitions explicitly.
- Preserve exact provenance (source turn ids) and image ids. Name every image you attach.

Three layers: layer="state" (what is true now, one entry per entity/attribute, UPDATE on change),
layer="history" (dated chain of events), layer="record" (atomic observations linked to source turns).
ADD is the normal operation. UPDATE only for corrections of the exact incorrect entry. Do not store chatter.

Output JSON only: {{"actions":[{{"operation":"ADD|UPDATE|DELETE|NOOP","layer":"state|history|record",
"text":"...","sources":["turn ids"],"images":["image ids"],"key":["entity","attribute"]|null,"target":entry_id|null}}]}}

Existing memories:
{memories}

New session {session}:
{turns}
"""

PROPOSER_PROMPT = """You are the sole scientific proposer for the next candidate in a controlled Recursive
Policy-Harness Evolution experiment for a personal memory manager trained with online GRPO.
Return exactly ONE bounded, experimentally testable change to the harness H = (mem, sig, opt),
supported by the evidence below. Keep the frozen evaluation protocol unchanged.
Allowed patch fields and values: {schema}
Return one JSON object: {{"title":..., "hypothesis":..., "measured_bottleneck":..., "patch": {{"sig.credit_scope":"final"}}}}

Current harness: {harness}
Diagnostic report (failures traced through the memory bank): {report}
"""

ANSWER_PROMPT = """You are evaluated on long-term conversational memory. Answer only from the retrieved memory and the
original source rounds below; if they conflict, trust the source rounds; rely on the most recent information.
{evidence}
Question: {question}"""

JUDGE_PROMPT = """Compare the Assistant's Answer with the Ground Truth and give a score of 0, 0.25, 0.5, 0.75 or 1.
Question: {question} Ground Truth: {gold} Assistant Answer: {pred}
Output JSON: {{"score": <number>, "reasoning": "<short>"}}"""


def render_manager_prompt(bank: MemoryBank, conv, s: int) -> str:
    mem = "\n".join(f"[{e.eid}] ({e.layer}) {e.text}  sources={list(e.sources)} images={list(e.images)}"
                    for e in sorted(bank.entries.values(), key=lambda e: e.eid)) or "(empty)"
    turns = "\n".join(f"{t.tid}: {t.text}" + (f" [image {t.image}]" if t.image else "")
                      for t in conv.sessions[s].turns)
    return MANAGER_PROMPT.format(memories=mem, session=s, turns=turns)


def render_proposer_prompt(report_json: str, H) -> str:
    from .harness import SCHEMA
    return PROPOSER_PROMPT.format(schema=json.dumps(SCHEMA), harness=H.key(), report=report_json)


def parse_transaction(raw: str) -> List[Op]:
    """Model output -> Op list. Anything malformed becomes an invalid Op that the Executor rejects,
    so format errors are penalised (R_fmt) instead of crashing training."""
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        acts = data["actions"]
    except Exception:
        return [Op("BAD")]
    ops = []
    for i, a in enumerate(acts if isinstance(acts, list) else []):
        try:
            key = tuple(a["key"]) if a.get("key") else None
            ops.append(Op(str(a["operation"]).upper(), a.get("layer", "record"), a.get("text", ""),
                          tuple(a.get("sources", ())), tuple(a.get("images", ())), key, a.get("target"),
                          (0, 0), i))
        except Exception:
            ops.append(Op("BAD", unit=i))
    return ops or [Op("NOOP")]


def ops_to_json(ops: Sequence[Op]) -> str:
    return json.dumps({"actions": [dict(operation=o.op, layer=o.layer, text=o.text, sources=list(o.sources),
                                        images=list(o.images), key=list(o.key) if o.key else None,
                                        target=o.target) for o in ops]})


class LLMManager:
    def __init__(self, generate: Callable[[str, int, float], List[str]]):
        self.generate = generate

    def sample_transactions(self, bank, conv, s, n=1, temperature=1.0):
        prompt = render_manager_prompt(bank, conv, s)
        return prompt, self.generate(prompt, n, temperature)


def _stamp_times(ops: List[Op], conv, s):
    for o in ops:
        if o.sources and o.sources[0] in conv.turns:
            o.time = conv.turns[o.sources[0]].time
    return ops


def sc_grpo_groups(manager: LLMManager, env: MemoryEnv, conv, G=8, fmt_penalty=0.2, greedy_prefix=None):
    """State-Conditioned GRPO data for one conversation: for every session with questions, draw G
    transactions from the SAME prior bank, execute each on a private copy, score on Q_t, standardise.
    Returns dicts {prompt, completion, reward, advantage}; the prefix bank advances with the greedy
    transaction (index 0 at temperature 0) so later sessions are conditioned on the policy's own state."""
    bank, records = env.new_bank(), []
    for s in range(len(conv.sessions)):
        qs = conv.questions_at(s)
        if qs:
            prompt, outs = manager.sample_transactions(bank, conv, s, G, 1.0)
            R, comp = [], []
            for raw in outs:
                b = bank.copy()
                ops = _stamp_times(parse_transaction(raw), conv, s)
                rep = env.write_ops(b, conv, s, ops)
                R.append(env.score(b, conv, qs)[0] - fmt_penalty * len(rep.rejected)); comp.append(raw)
            R = np.array(R)
            A = (R - R.mean()) / (R.std() + 1e-6) if R.std() > 1e-9 else np.zeros_like(R)
            records += [dict(prompt=prompt, completion=c, reward=float(r), advantage=float(a))
                        for c, r, a in zip(comp, R, A)]
        prompt, outs = manager.sample_transactions(bank, conv, s, 1, 0.0)
        env.write_ops(bank, conv, s, _stamp_times(parse_transaction(outs[0]), conv, s))
    return records


def export_sft_jsonl(convs, teacher: Callable, env: MemoryEnv, path: str, rng) -> int:
    """Environment-generated SFT data: teacher unit-decisions are compiled to validated transactions and
    paired with the exact prompt the manager will see. Only completion tokens should enter the loss."""
    n = 0
    with open(path, "w") as f:
        for conv in convs:
            bank = env.new_bank()
            for s, sess in enumerate(conv.sessions):
                dec = teacher.decide_session(sess, rng, False)
                prompt = render_manager_prompt(bank, conv, s)
                ops = []
                tmp = bank.copy()
                for d in dec:                                  # compile against the evolving bank state
                    t = sess.turns[d.unit]
                    new = compile_unit(perceive(t), t, d, tmp, True)
                    env.write_ops(tmp, conv, s, new)
                    ops += new
                env.write_ops(bank, conv, s, [Op(**{**o.__dict__}) for o in ops])
                f.write(json.dumps(dict(prompt=prompt, completion=ops_to_json(ops))) + "\n"); n += 1
    return n
