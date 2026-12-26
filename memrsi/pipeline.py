"""End-to-end MemRSI pipeline for one seed:
   Env -> (prompt-style baselines) -> SFT -> SC-GRPO (E0) -> Recursive Policy-Harness Evolution (E1..)
plus the paper's controls: standard GRPO, matched continuation, fixed best-evolved harness from SFT,
and read-path ablations (no source links / no layers)."""
from __future__ import annotations
import copy
import numpy as np

from .data import make_split
from .env import MemoryEnv
from .evolution import RuleProposer, recursive_evolution
from .harness import Harness
from .policy import HEURISTIC, ORACLE, STORE_ALL, TabularManager
from .train import evaluate, sft, teacher_demos, train, train_until_saturation


SAT = dict(max_updates=200, eval_every=10, patience=4)   # train H0 to validation saturation


def env_for(H: Harness) -> MemoryEnv:
    return MemoryEnv(k=H.mem.retrieval_k, extra_links=H.mem.extra_source_links)


def run_seed(seed: int, n_train=16, n_val=12, n_test=24, rounds=4, B=20, n_demo_sessions=24, quiet=True):
    log = (lambda *a: None) if quiet else print
    train_c = make_split("t", n_train, seed=1000 + seed)
    val_c = make_split("v", n_val, seed=2000 + seed)
    test_c = make_split("x", n_test, seed=3000 + seed)
    eval_env = MemoryEnv(k=3)                      # frozen evaluation read path
    H0 = Harness()
    rng = np.random.default_rng(seed)
    out = {"seed": seed}
    ev = lambda m, env=eval_env: evaluate(m, test_c, env)

    out["store_all"] = ev(STORE_ALL)
    out["heuristic"] = ev(HEURISTIC)
    out["reference_rule"] = ev(ORACLE)
    out["untrained"] = ev(TabularManager())
    # read-path ablations on the best hand-written manager (source links / layers)
    out["heuristic_no_source_links"] = ev(HEURISTIC, MemoryEnv(k=3, use_source_links=False))

    # ---- Component 2: initial memory policy training -------------------------------------
    p_sft = sft(TabularManager(), teacher_demos(train_c, n_demo_sessions, rng))
    out["sft"] = ev(p_sft)
    E0, curve = train_until_saturation(p_sft, p_sft, train_c, val_c, H0, env_for(H0), eval_env, seed=seed, **SAT)
    out["sc_grpo_E0"] = ev(E0)
    out["sc_grpo_updates"] = curve[-1][0] if curve else 0
    gr, _ = train_until_saturation(p_sft, p_sft, train_c, val_c, H0, env_for(H0), eval_env, seed=seed, mode="std", **SAT)
    out["standard_grpo"] = ev(gr)

    # ---- Component 3: recursive policy-harness evolution ---------------------------------
    theta, H, attempts, chain = recursive_evolution(E0, H0, train_c, val_c, env_for, eval_env, rounds=rounds, B=B,
                                                    proposer=RuleProposer(), seed=seed, log=log)
    out["memrsi"] = ev(theta)
    out["chain"] = [dict(name=n, val=v, test=ev(t)["overall"]) for n, t, _, v in chain]
    out["attempts"] = [a.__dict__ for a in attempts]
    out["final_harness"] = H.to_dict()
    n_trained = sum(a.v_child is not None for a in attempts)
    # control 1: matched continuation under the INITIAL harness, same number of extra updates
    cont = train(E0, E0, train_c, H0, env_for(H0), B * max(n_trained, 1), seed=seed + 777)
    out["matched_continuation"] = ev(cont)
    # control 2: final evolved harness applied from SFT with the same total update count
    total = out["sc_grpo_updates"] + B * max(n_trained, 1)
    fh = train(p_sft, p_sft, train_c, H, env_for(H), total, seed=seed + 999)
    out["fixed_best_harness_from_sft"] = ev(fh)
    out["bank_tokens_memrsi"] = out["memrsi"]["bank_tokens"]
    out["policy_table"] = theta.describe()
    return out
