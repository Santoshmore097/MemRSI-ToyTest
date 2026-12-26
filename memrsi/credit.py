"""Component 3b - credit structures a revision can switch on (paper Sec. 4.4 / App. A.4).

  segmentation  Seg_H : split a transaction into spans (units)
  replay        Delta_i : contribution of each span, measured by deterministic executor replay
                          ("remove a suspected operation, replay the rest, see whether the answer changes")
  router        C_H   : redistribute the session-level group advantage A_g into span-level advantages
                          with conservation  sum_i A~_i = A_g  (paper Eq. 11)"""
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .actions import UnitDecision


def segment(decisions: Sequence[UnitDecision], how: str) -> List[List[int]]:
    units = [d.unit for d in decisions]
    if how == "unit":
        return [[u] for u in units]
    if how == "state_change":
        segs, rest = [], []
        for d in decisions:
            (segs.append([d.unit]) if d.changes_state() else rest.append(d.unit))
        return segs + ([rest] if rest else [])
    raise ValueError(how)


def supported(decisions: Sequence[UnitDecision], seg: List[int]) -> bool:
    """A span has replay support iff it contains at least one real (non-NOOP) operation."""
    by = {d.unit: d for d in decisions}
    return any(by[u].has_effect() for u in seg)


def route(A_g: float, deltas: Sequence[float], is_supported: Sequence[bool], opt) -> Tuple[List[float], dict]:
    """Return per-segment advantages (mean-normalised: sum_S a_i / |S| == A_g) + diagnostics."""
    n = len(deltas)
    S = [i for i in range(n) if is_supported[i]]
    adv = [0.0] * n
    info = dict(n_supported=len(S), n_seg=n, conserved=True)
    if S:
        vals = np.array([deltas[i] for i in S], dtype=float)
        pool = vals if opt.variance_control == "supported" else np.array(deltas, dtype=float)
        z = (vals - pool.mean()) / (pool.std() + opt.credit_scale)
        z = z - z.mean()                                   # enforce conservation exactly
        a = A_g + opt.credit_mix * z
        for j, i in enumerate(S):
            adv[i] = float(a[j])
        info["conserved"] = bool(abs(sum(adv[i] for i in S) / len(S) - A_g) < 1e-8)
    if opt.unsupported_credit == "session":
        for i in range(n):
            if not is_supported[i]:
                adv[i] = A_g
    return adv, info
