"""Component 2 - Memory Policy Learning:  SFT warm-up + State-Conditioned GRPO (SC-GRPO).

SC-GRPO (paper Sec. 3.2): for session s_t, G rollouts are drawn from the SAME historical memory state
M_{t-1}; each rollout's transaction is executed on a private copy of that state; each candidate bank is
scored on the questions whose last supporting clue is in s_t:
        R_j = R_QA - R_fmt + lambda_img * R_img ;   A_j = (R_j - mean) / (std + eps)
The advantage is applied through the clipped GRPO objective with KL regularisation. Under a revised
harness the same machinery redistributes A_j over spans with replay-measured credit (credit.py)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .actions import HEADS, KINDS, UnitDecision, valid_options
from .credit import route, segment, supported
from .env import MemoryEnv
from .harness import Harness
from .policy import TabularManager, softmax
from .text import perceive


# ============================== optimiser ====================================================
class Adam:
    def __init__(self, theta, lr):
        self.lr, self.t = lr, 0
        self.m = {h: np.zeros_like(x) for h, x in theta.items()}
        self.v = {h: np.zeros_like(x) for h, x in theta.items()}

    def ascend(self, theta, grads, b1=0.9, b2=0.99):
        self.t += 1
        for h in theta:
            self.m[h] = b1 * self.m[h] + (1 - b1) * grads[h]
            self.v[h] = b2 * self.v[h] + (1 - b2) * grads[h] ** 2
            mh, vh = self.m[h] / (1 - b1 ** self.t), self.v[h] / (1 - b2 ** self.t)
            theta[h] += self.lr * mh / (np.sqrt(vh) + 1e-8)


# ============================== SFT warm-up ==================================================
# A *biased but valid* teacher (stand-in for audited Gemini transactions): it writes generic image
# captions most of the time and sometimes stores chatter. SFT therefore teaches valid structure, not
# the optimal policy - that is what RL has to add.
TEACHER = {
    "fact":       {"record": {"NOOP": .45, "FULL": .30, "COMPRESSED": .25}, "state": {"SET": .7, "NONE": .3},
                   "history": {"NONE": .55, "ADD": .45}, "old": {"KEEP": 1.}},
    "transition": {"record": {"FULL": .4, "COMPRESSED": .3, "NOOP": .3}, "state": {"SET": .7, "NONE": .3},
                   "history": {"NONE": .6, "ADD": .4}, "old": {"UPDATE": .45, "KEEP": .35, "DELETE": .2}},
    "correction": {"record": {"FULL": .4, "COMPRESSED": .25, "NOOP": .35}, "state": {"SET": .7, "NONE": .3},
                   "history": {"NONE": .6, "ADD": .4}, "old": {"UPDATE": .5, "DELETE": .3, "KEEP": .2}},
    "chatter":    {"record": {"FULL": .4, "NOOP": .35, "COMPRESSED": .25}, "state": {"NONE": 1.},
                   "history": {"NONE": 1.}, "old": {"KEEP": 1.}},
    "visual":     {"record": {"VISUAL_GENERIC": .5, "FULL": .25, "VISUAL_NAMED": .15, "COMPRESSED": .05, "NOOP": .05},
                   "state": {"NONE": 1.}, "history": {"NONE": 1.}, "old": {"KEEP": 1.}},
    "recall":     {"record": {"FULL": .4, "NOOP": .35, "COMPRESSED": .25}, "state": {"NONE": 1.},
                   "history": {"NONE": 1.}, "old": {"KEEP": 1.}},
}


def teacher_demos(convs, n_sessions, rng) -> List[Tuple[int, Dict[str, int]]]:
    pool = [(c, s) for c in convs for s in range(len(c.sessions))]
    rng.shuffle(pool)
    demos = []
    for c, s in pool[:n_sessions]:
        for turn in c.sessions[s].turns:
            kind = perceive(turn).kind
            dec = {}
            for h in HEADS:
                names, p = zip(*TEACHER[kind][h].items())
                assert set(names) <= valid_options(h, kind)           # "audited": always executable
                dec[h] = HEADS[h].index(names[rng.choice(len(names), p=np.array(p) / sum(p))])
            demos.append((KINDS.index(kind), dec))
    return demos


def sft(policy: TabularManager, demos, steps=150, lr=0.1) -> TabularManager:
    """Cross-entropy on teacher decisions (the 'transaction tokens'; prompts are not in the loss)."""
    pol = policy.clone()
    opt = Adam(pol.theta, lr)
    for _ in range(steps):
        grads = {h: np.zeros_like(t) for h, t in pol.theta.items()}
        for k, dec in demos:
            for h, a in dec.items():
                p = softmax(pol.theta[h][k])
                g = -p; g[a] += 1.0
                grads[h][k] += g
        for h in grads:
            grads[h] /= len(demos)
        opt.ascend(pol.theta, grads)
    return pol


# ============================== rollouts, credit, gradients ==================================
@dataclass
class Rollout:
    dec: List[UnitDecision]
    score: float = 0.0
    n_rej: int = 0
    reward: float = 0.0
    unit_adv: Dict[int, float] = None


class Caches:
    """Per-update caches of greedy prefix banks / greedy continuations (policy is fixed inside an update)."""

    def __init__(self):
        self.greedy, self.prefix = {}, {}


def greedy_dec(env, policy, conv, s, C: Caches):
    k = (conv.cid, s)
    if k not in C.greedy:
        C.greedy[k] = policy.decide_session(conv.sessions[s], None, True)
    return C.greedy[k]


def prefix_bank(env, policy, conv, t, C: Caches):
    k = (conv.cid, t)
    if k not in C.prefix:
        if t == 0:
            C.prefix[k] = env.new_bank()
        else:
            b = prefix_bank(env, policy, conv, t - 1, C).copy()
            env.write_session(b, conv, t - 1, greedy_dec(env, policy, conv, t - 1, C))
            C.prefix[k] = b
    return C.prefix[k]


def value_after(env, policy, conv, t, M_prev, dec, drop, scope, C: Caches) -> float:
    b = M_prev.copy()
    env.write_session(b, conv, t, dec, drop)
    if scope == "session":
        return env.score(b, conv, conv.questions_at(t))[0]
    for s in range(t + 1, len(conv.sessions)):                      # continue greedily to the FINAL bank
        env.write_session(b, conv, s, greedy_dec(env, policy, conv, s, C))
    return env.score(b, conv, conv.questions)[0]


def r_img(env, conv, bank_decisions_bank) -> float:
    """Optional image-grounding reward: fraction of image-bearing records whose text names the image
    (checked against the source turn)."""
    from .bank import tokenize
    good = tot = 0
    for e in bank_decisions_bank.entries.values():
        if e.images:
            tot += 1
            v = perceive(conv.turns[e.sources[0]])
            good += tokenize(v.name) <= e.toks if v.name else 0
    return good / tot if tot else 0.0


def collect_group(env, policy, conv, t, H: Harness, rng, C: Caches):
    """SC-GRPO group for session t: G rollouts from the shared state M_{t-1}."""
    M_prev = prefix_bank(env, policy, conv, t, C)
    qs = conv.questions_at(t)
    G = H.opt.group_size
    rolls = []
    for _ in range(G):
        dec = policy.decide_session(conv.sessions[t], rng, False)
        b = M_prev.copy()
        rep = env.write_session(b, conv, t, dec)
        sc = env.score(b, conv, qs)[0]
        ri = r_img(env, conv, b) if H.sig.lambda_img > 0 else 0.0
        R = sc - H.sig.fmt_penalty * len(rep.rejected) + H.sig.lambda_img * ri
        rolls.append(Rollout(dec, sc, len(rep.rejected), R))
    R = np.array([r.reward for r in rolls])
    A = (R - R.mean()) / (R.std() + 1e-6) if R.std() > 1e-9 else np.zeros(G)

    stats = dict(conserved=True, n_supported=0, n_seg=0)
    for r, A_j in zip(rolls, A):
        if H.sig.credit_granularity == "session":
            r.unit_adv = {d.unit: float(A_j) for d in r.dec}
        else:
            segs = segment(r.dec, H.opt.segmentation)
            sup = [supported(r.dec, s) for s in segs]
            full = value_after(env, policy, conv, t, M_prev, r.dec, frozenset(), H.sig.credit_scope, C)
            deltas = [full - value_after(env, policy, conv, t, M_prev, r.dec, frozenset(s), H.sig.credit_scope, C)
                      if sp else 0.0 for s, sp in zip(segs, sup)]
            adv, info = route(float(A_j), deltas, sup, H.opt)
            r.unit_adv = {u: adv[i] for i, s in enumerate(segs) for u in s}
            stats["conserved"] &= info["conserved"]
            stats["n_supported"] += info["n_supported"]; stats["n_seg"] += info["n_seg"]
    return rolls, stats


def _items(rolls_list):
    """flatten (decision-head) tuples: per head -> arrays of kind, action, advantage, old logp"""
    it = {h: ([], [], [], []) for h in HEADS}
    for rolls in rolls_list:
        for r in rolls:
            for d in r.dec:
                a = r.unit_adv.get(d.unit, 0.0)
                for h in HEADS:
                    it[h][0].append(KINDS.index(d.kind)); it[h][1].append(d.dec[h])
                    it[h][2].append(a); it[h][3].append(d.logp[h])
    return {h: tuple(np.array(x) for x in v) for h, v in it.items()}


def policy_step(policy, ref, opt: Adam, items, H: Harness):
    """Clipped GRPO objective + KL(pi || pi_ref), mu inner epochs on the same rollouts."""
    eps, beta = H.opt.clip_eps, H.opt.kl_beta
    n_total = sum(len(v[0]) for v in items.values())
    for _ in range(H.opt.mu):
        grads = {h: np.zeros_like(t) for h, t in policy.theta.items()}
        for h, (ks, acts, adv, lo) in items.items():
            if len(ks) == 0:
                continue
            P = softmax(policy.theta[h])
            cnt = np.zeros(len(KINDS))
            for k, a, A, l0 in zip(ks, acts, adv, lo):
                p = P[k]
                ratio = np.exp(np.log(p[a]) - l0)
                cnt[k] += 1
                if (A > 0 and ratio > 1 + eps) or (A < 0 and ratio < 1 - eps) or A == 0:
                    continue
                g = -p.copy(); g[a] += 1.0
                grads[h][k] += A * ratio * g
            if beta > 0:
                Q = softmax(ref.theta[h])
                for k in range(len(KINDS)):
                    if cnt[k]:
                        lr_ = np.log(P[k] + 1e-12) - np.log(Q[k] + 1e-12)
                        kl = float((P[k] * lr_).sum())
                        grads[h][k] -= beta * cnt[k] * P[k] * (lr_ - kl)
        for h in grads:
            grads[h] /= max(n_total / len(HEADS), 1)
        opt.ascend(policy.theta, grads)


def sc_grpo_update(policy, ref, opt, convs, H: Harness, env, rng) -> dict:
    C = Caches()
    need_all = H.sig.credit_granularity == "operation" and H.sig.credit_scope == "final"
    pool = [(c, s) for c in convs for s in range(len(c.sessions)) if need_all or c.questions_at(s)]
    idx = rng.choice(len(pool), size=min(H.opt.batch_sessions, len(pool)), replace=False)
    groups, st = [], dict(conserved=True, n_supported=0, n_seg=0, mean_score=0.0)
    for i in idx:
        c, s = pool[i]
        rolls, info = collect_group(env, policy, c, s, H, rng, C)
        groups.append(rolls)
        st["conserved"] &= info["conserved"]; st["n_supported"] += info["n_supported"]; st["n_seg"] += info["n_seg"]
        st["mean_score"] += np.mean([r.score for r in rolls]) / len(idx)
    policy_step(policy, ref, opt, _items(groups), H)
    return st


def standard_grpo_update(policy, ref, opt, convs, H: Harness, env, rng) -> dict:
    """Control: roll out WHOLE conversations; one reward per trajectory shared by every decision."""
    groups = []
    for c in [convs[i] for i in rng.choice(len(convs), size=min(3, len(convs)), replace=False)]:
        rolls = []
        for _ in range(H.opt.group_size):
            bank, decs, rej = env.new_bank(), [], 0
            for s, sess in enumerate(c.sessions):
                d = policy.decide_session(sess, rng, False)
                rej += len(env.write_session(bank, c, s, d).rejected)
                decs.append(d)
            sc = env.score(bank, c, c.questions)[0]
            rolls.append((decs, sc - H.sig.fmt_penalty * rej / len(c.sessions)))
        R = np.array([x[1] for x in rolls])
        A = (R - R.mean()) / (R.std() + 1e-6) if R.std() > 1e-9 else np.zeros(len(R))
        group = []
        for (decs, _), a in zip(rolls, A):
            flat = [d for ds in decs for d in ds]
            ro = Rollout([UnitDecision(i, d.tid, d.kind, d.dec, d.logp) for i, d in enumerate(flat)])
            ro.unit_adv = {i: float(a) for i in range(len(flat))}
            group.append(ro)
        groups.append(group)
    policy_step(policy, ref, opt, _items(groups), H)
    return {}


# ============================== evaluation ===================================================
def evaluate(manager, convs, env, rng=None) -> dict:
    by, rej = {}, 0
    tot_tokens = 0
    for c in convs:
        bank, _, r = env.run_conversation(manager, c)
        rej += r
        tot_tokens += bank.size_tokens()
        for res in env.score(bank, c, c.questions)[1]:
            by.setdefault(res.question.qtype, []).append(res.score)
    allv = [x for v in by.values() for x in v]
    return dict(overall=float(np.mean(allv)) * 100, **{k: float(np.mean(v)) * 100 for k, v in by.items()},
                rejected_ops=rej, bank_tokens=tot_tokens / len(convs))


def train(policy, ref, convs, H: Harness, env, n_updates, seed, mode="sc") -> TabularManager:
    """U_H^(B)(theta): B optimiser updates under harness H."""
    pol = policy.clone()
    opt = Adam(pol.theta, H.opt.lr)
    rng = np.random.default_rng(seed)
    fn = sc_grpo_update if mode == "sc" else standard_grpo_update
    for _ in range(n_updates):
        fn(pol, ref, opt, convs, H, env, rng)
    return pol


def train_until_saturation(policy, ref, convs, val_convs, H, env, eval_env, seed, max_updates=80,
                           eval_every=5, patience=3, mode="sc"):
    """Fixed-harness training to validation saturation -> E_0."""
    pol = policy.clone()
    opt = Adam(pol.theta, H.opt.lr)
    rng = np.random.default_rng(seed)
    fn = sc_grpo_update if mode == "sc" else standard_grpo_update
    best, best_pol, bad, curve = -1, pol.clone(), 0, []
    for u in range(1, max_updates + 1):
        fn(pol, ref, opt, convs, H, env, rng)
        if u % eval_every == 0:
            v = evaluate(pol, val_convs, eval_env)["overall"]
            curve.append((u, v))
            if v > best + 1e-9:
                best, best_pol, bad = v, pol.clone(), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    return best_pol, curve
