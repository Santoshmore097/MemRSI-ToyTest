"""Component 3a - the harness H = (H_mem, H_sig, H_opt) and its revisions.

H_mem : how the bank is constructed / how records are retrieved at *training reward time*
H_sig : what feedback is measured (reward terms, credit granularity, credit scope)
H_opt : how that feedback enters the policy update (segmentation, variance control, lr, KL, ...)

A revision r_k is a small, schema-validated patch  H' = H (+) r_k  that the manager proposes from its own
failure report (paper Eq. 8). The evaluation read path is NOT part of the revisable harness."""
from __future__ import annotations
import copy
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class HMem:
    retrieval_k: int = 3              # reward-time retrieval (eval protocol is fixed elsewhere)
    extra_source_links: bool = False  # "Memory Build": link records to the preceding turn as well


@dataclass
class HSig:
    credit_granularity: str = "session"   # session | operation
    credit_scope: str = "session"         # session | final   (where per-operation credit is measured)
    fmt_penalty: float = 0.2              # R_fmt weight per rejected operation
    lambda_img: float = 0.0               # weight of the optional image-grounding reward


@dataclass
class HOpt:
    segmentation: str = "unit"            # unit | state_change
    variance_control: str = "all"         # all | supported
    unsupported_credit: str = "zero"      # zero | session
    credit_mix: float = 1.0
    credit_scale: float = 0.05
    lr: float = 0.05
    kl_beta: float = 0.02
    clip_eps: float = 0.2
    group_size: int = 6
    batch_sessions: int = 6
    mu: int = 2


@dataclass
class Harness:
    mem: HMem = field(default_factory=HMem)
    sig: HSig = field(default_factory=HSig)
    opt: HOpt = field(default_factory=HOpt)

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def to_dict(self):
        return asdict(self)


SCHEMA: Dict[str, list] = {
    "mem.retrieval_k": [2, 3, 4, 6, 8],
    "mem.extra_source_links": [False, True],
    "sig.credit_granularity": ["session", "operation"],
    "sig.credit_scope": ["session", "final"],
    "sig.fmt_penalty": [0.0, 0.1, 0.2, 0.5],
    "sig.lambda_img": [0.0, 0.1, 0.3],
    "opt.segmentation": ["unit", "state_change"],
    "opt.variance_control": ["all", "supported"],
    "opt.unsupported_credit": ["zero", "session"],
    "opt.credit_mix": [0.25, 0.5, 1.0, 2.0],
    "opt.lr": [0.02, 0.05, 0.1],
    "opt.kl_beta": [0.0, 0.02, 0.1],
    "opt.group_size": [4, 6, 8, 12],
}


@dataclass
class Revision:
    title: str
    hypothesis: str
    patch: Dict[str, Any]          # dotted field -> value, e.g. {"sig.credit_scope": "final"}
    measured_bottleneck: str = ""

    @property
    def component(self) -> str:
        return "+".join(sorted({k.split(".")[0] for k in self.patch}))

    @staticmethod
    def from_json(s: str) -> "Revision":
        d = json.loads(s)
        return Revision(d.get("title", "untitled"), d.get("hypothesis", ""), dict(d["patch"]),
                        d.get("measured_bottleneck", ""))


def apply_revision(H: Harness, r: Revision) -> Harness:
    """H (+) r : raises ValueError if the patch leaves the allowed schema."""
    H2 = copy.deepcopy(H)
    for dotted, val in r.patch.items():
        if dotted not in SCHEMA or val not in SCHEMA[dotted]:
            raise ValueError(f"revision outside schema: {dotted}={val!r}")
        comp, name = dotted.split(".")
        setattr(getattr(H2, comp), name, val)
    return H2
