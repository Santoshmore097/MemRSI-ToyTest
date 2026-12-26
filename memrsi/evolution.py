"""Component 3 - Recursive Policy-Harness Evolution  (paper Sec. 3.3, Algorithm 1).

for k = 0..K-1:
    D_k   <- diagnostic report from the training rollouts of pi_theta_k, traced through the memory bank
    r_k   ~  pi_theta_k( . | D_k, H_k )                     # the CURRENT manager proposes the revision
    H'_k  <- H_k (+) r_k ;  reject without training if verification fails
    theta'<- U_{H'_k}^{(B)}(theta_k)                         # learn under the revised harness
    if V(theta') > V(theta_k): promote (theta', H')  else keep (theta_k, H_k)

Diagnosis uses provenance: a wrong answer is traced to the entries the reader saw, the ops that wrote
them, and the source observations -> failure causes + whether the responsible write happened in an
EARLIER session than the question (delayed credit)."""
from __future__ import annotations
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import numpy as np

from .bank import tokenize
from .harness import Harness, Revision, SCHEMA, apply_revision
from .policy import TabularManager
from .text import perceive, RE_Q_VIS
from .train import Adam, Caches, collect_group, evaluate, train


# ============================== diagnosis ====================================================
@dataclass
class Diagnosis:
    n_questions: int = 0
    n_failures: int = 0
    causes: Counter = field(default_factory=Counter)
    delayed_failures: int = 0
    rejected_ops: int = 0
    units: int = 0
    noop_units: int = 0
    chatter_stored: int = 0

    @property
    def failure_rate(self): return self.n_failures / max(self.n_questions, 1)
    @property
    def delayed_frac(self): return self.delayed_failures / max(self.n_failures, 1)
    @property
    def noop_frac(self): return self.noop_units / max(self.units, 1)

    def summary(self) -> str:
        return json.dumps(dict(failure_rate=round(self.failure_rate, 3), causes=dict(self.causes),
                               delayed_failure_fraction=round(self.delayed_frac, 3),
                               rejected_ops=self.rejected_ops, noop_unit_fraction=round(self.noop_frac, 3),
                               chatter_records_stored=self.chatter_stored), indent=1)


def _classify(env, conv, bank, res):
    """Trace one failed question back to a cause and the session of the responsible write."""
    q = res.question
    alive = list(bank.entries.values())
    if q.qtype == "visual":
        gold = [e for e in alive if q.answer in e.images]
        share_s = conv.turns[q.clue_tids[0]].session
        if not gold:
            return "visual_not_attached", share_s
        name = tokenize(perceive(conv.turns[q.clue_tids[0]]).name)
        if not any(name <= e.toks for e in gold):
            return "name_not_retrievable", share_s
        return "crowded_out", share_s
    if q.qtype == "history":
        orig_tid = q.clue_tids[0]
        stored = [e for e in alive if orig_tid in e.sources or q.answer in e.toks]
        if not stored:
            return "original_lost", conv.turns[orig_tid].session
        return "crowded_out", q.session
    latest = [e for e in alive if q.clue_tids[-1] in e.sources or q.answer in e.toks]
    if not latest:
        return "latest_not_stored", q.session
    return "stale_or_crowded", q.session


def diagnose(env, policy, convs, rng) -> Diagnosis:
    D = Diagnosis()
    for c in convs:
        bank, decs, rej = env.run_conversation(policy, c, rng, greedy=False)
        D.rejected_ops += rej
        for ds in decs:
            for d in ds:
                D.units += 1
                D.noop_units += not d.has_effect()
                D.chatter_stored += d.kind == "chatter" and d.names()["record"] != "NOOP"
        for res in env.score(bank, c, c.questions)[1]:
            D.n_questions += 1
            if res.score < 0.5:
                D.n_failures += 1
                cause, resp = _classify(env, c, bank, res)
                D.causes[cause] += 1
                D.delayed_failures += resp < res.question.session
    return D


# ============================== proposers ====================================================
class RuleProposer:
    """Deterministic stand-in for 'the manager reads its failure report and proposes ONE bounded,
    testable harness change'. Each candidate is scored by how strongly the report supports its hypothesis."""

    def propose(self, D: Diagnosis, H: Harness, tried: set) -> Optional[Revision]:
        c: List[tuple] = []
        sg, sc = H.sig.credit_granularity, H.sig.credit_scope
        if sg == "session":
            c.append((0.6 + 2.5 * D.delayed_frac, Revision(
                "Per-operation credit measured on the final bank",
                f"{D.delayed_frac:.0%} of failures trace to a write made sessions before the question that "
                "needs it (e.g. a caption that dropped an image's name); a session-level reward cannot see "
                "that value, so measure each operation's contribution by replay on the final bank.",
                {"sig.credit_granularity": "operation", "sig.credit_scope": "final"},
                "delayed value of writes")))
            c.append((1.0 + D.failure_rate, Revision(
                "Per-operation credit by leave-one-out replay",
                "A single session reward is shared by every operation; failures remain although most "
                "operations in a transaction are fine -> measure each operation's contribution by replay.",
                {"sig.credit_granularity": "operation"}, "credit shared by all operations")))
        if sg == "operation" and sc == "session":
            c.append((0.5 + 2 * D.delayed_frac, Revision(
                "Measure credit on the final bank",
                f"{D.delayed_frac:.0%} of remaining failures trace to a write from an earlier session; "
                "a write's value only shows when a later question needs it.",
                {"sig.credit_scope": "final"}, "delayed value of writes")))
        if sg == "operation":
            if H.opt.segmentation == "unit":
                c.append((0.4 + D.failure_rate, Revision(
                    "Group credit at state-changing operations",
                    "Pure ADD/NOOP units rarely interact with state; credit them as one group and give "
                    "state-changing operations their own span.", {"opt.segmentation": "state_change"},
                    "noisy per-unit credit")))
            if H.opt.variance_control == "all":
                c.append((0.3 + D.noop_frac, Revision(
                    "Restrict variance control to supported operations",
                    "Unsupported (NOOP) spans enter the credit normaliser with zero credit and distort its scale.",
                    {"opt.variance_control": "supported"}, "normaliser polluted by unsupported spans")))
            if H.opt.unsupported_credit == "zero":
                c.append((0.2 + D.noop_frac, Revision(
                    "Fall back to session advantage for unsupported spans",
                    "NOOP spans have no replay support and receive zero credit, so skipping is never reinforced.",
                    {"opt.unsupported_credit": "session"}, "NOOP decisions unlearned")))
            if H.opt.credit_mix < 2.0:
                c.append((0.1, Revision("Amplify credit signal", "Operation credit is under-weighted vs the "
                                        "session advantage.", {"opt.credit_mix": 2.0}, "weak credit signal")))
        # memory-side candidates: the paper found these do NOT help; they stay in the search space
        crowd = D.causes.get("crowded_out", 0) + D.causes.get("stale_or_crowded", 0)
        if H.mem.retrieval_k < 8:
            c.append((0.15 + crowd / max(D.n_failures, 1) * 0.5, Revision(
                "Larger reward-time retrieval (Memory Read)", "Crowd-out failures: let the reward see more entries.",
                {"mem.retrieval_k": 8}, "crowded_out")))
        if not H.mem.extra_source_links:
            c.append((0.1, Revision("Link records to preceding turn (Memory Build)",
                                    "Wider provenance closure may recover evidence.",
                                    {"mem.extra_source_links": True}, "missing evidence")))
        for _, r in sorted(c, key=lambda x: -x[0]):
            if (H.key(), json.dumps(r.patch, sort_keys=True)) not in tried:
                return r
        return None


class LLMProposer:
    """The same interface backed by an LLM: `generate(prompt) -> str` must return one JSON object
    {title, hypothesis, measured_bottleneck, patch:{dotted.field: value}} (see llm.PROPOSER_PROMPT)."""

    def __init__(self, generate: Callable[[str], str]):
        self.generate = generate

    def propose(self, D: Diagnosis, H: Harness, tried: set) -> Optional[Revision]:
        from .llm import render_proposer_prompt
        raw = self.generate(render_proposer_prompt(D.summary(), H))
        try:
            r = Revision.from_json(raw[raw.index("{"): raw.rindex("}") + 1])
            apply_revision(H, r)
        except Exception:
            return None
        return None if (H.key(), json.dumps(r.patch, sort_keys=True)) in tried else r


# ============================== verification =================================================
def verify_revision(env_for, policy, H: Harness, H2: Harness, convs, seed=0):
    """Before any training: the revision must run on the intended decisions and yield finite, conserved
    learning signals; credit revisions must actually change the signal ('activation')."""
    if H2.key() == H.key():
        return False, "no_change"
    rng = np.random.default_rng(seed)
    env = env_for(H2)
    C = Caches()
    changed = False
    for c in convs[:2]:
        for s in range(len(c.sessions)):
            if not (c.questions_at(s) or H2.sig.credit_scope == "final"):
                continue
            rolls, info = collect_group(env, policy, c, s, H2, np.random.default_rng(seed + s), C)
            adv = np.array([a for r in rolls for a in r.unit_adv.values()])
            if not np.isfinite(adv).all():
                return False, "non_finite_signal"
            if not info["conserved"]:
                return False, "credit_not_conserved"
            changed |= bool(np.abs(adv).sum() > 0)
        if changed:
            break
    credit_rev = (H2.sig, H2.opt) != (H.sig, H.opt)
    if credit_rev and not changed:
        return False, "inactive"
    return True, "ok"


# ============================== Algorithm 1 ==================================================
@dataclass
class Attempt:
    k: int
    title: str
    component: str
    patch: dict
    decision: str          # retained | not_retained | rejected_pre_training
    v_parent: float
    v_child: Optional[float]


def recursive_evolution(policy0: TabularManager, H0: Harness, train_convs, val_convs, env_for, eval_env,
                        rounds: int, B: int, proposer, seed: int = 0, max_rejected: int = 10, log=print):
    """Returns (theta_K, H_K, attempts, retained_chain[(name, theta, H, V)])."""
    theta, H = policy0.clone(), H0
    V = lambda p: evaluate(p, val_convs, eval_env)["overall"]
    v_cur = V(theta)
    attempts, chain, tried, n_rej, n_ret = [], [("E0", theta.clone(), H, v_cur)], set(), 0, 0
    for k in range(rounds * 3):                       # at most `rounds` retained revisions
        if n_ret >= rounds or n_rej >= max_rejected:
            break
        D = diagnose(env_for(H), theta, train_convs, np.random.default_rng(seed * 1000 + k))
        r = proposer.propose(D, H, tried)
        if r is None:
            log("  proposer has no further candidates"); break
        tried.add((H.key(), json.dumps(r.patch, sort_keys=True)))
        H2 = apply_revision(H, r)
        ok, why = verify_revision(env_for, theta, H, H2, train_convs, seed + k)
        if not ok:
            attempts.append(Attempt(k, r.title, r.component, r.patch, f"rejected_pre_training({why})", v_cur, None))
            n_rej += 1; log(f"  [{k}] {r.title}: rejected before training ({why})"); continue
        theta2 = train(theta, theta, train_convs, H2, env_for(H2), B, seed=seed * 1000 + 17 * k + 5)
        v2 = V(theta2)
        keep = v2 > v_cur
        attempts.append(Attempt(k, r.title, r.component, r.patch, "retained" if keep else "not_retained", v_cur, v2))
        log(f"  [{k}] {r.component:<8} {r.title}: V {v_cur:.2f} -> {v2:.2f}  {'RETAINED' if keep else 'rejected'}")
        if keep:
            theta, H, v_cur, n_ret = theta2, H2, v2, n_ret + 1
            chain.append((f"E{n_ret}", theta.clone(), H, v_cur))
        else:
            n_rej += 1
    return theta, H, attempts, chain
