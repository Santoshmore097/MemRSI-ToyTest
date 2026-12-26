import json, sys, os, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from memrsi.actions import HEADS, UnitDecision
from memrsi.bank import Executor, MemoryBank, Op
from memrsi.credit import route, segment
from memrsi.data import make_split
from memrsi.env import MemoryEnv
from memrsi.evolution import RuleProposer, diagnose, verify_revision
from memrsi.harness import Harness, Revision, apply_revision, HOpt
from memrsi.llm import LLMManager, ops_to_json, parse_transaction, sc_grpo_groups, export_sft_jsonl
from memrsi.pipeline import env_for
from memrsi.policy import HEURISTIC, ORACLE, TabularManager
from memrsi.train import evaluate, sft, teacher_demos, train

CONVS = make_split("t", 4, seed=5)


def test_executor_validates_sources_images_targets():
    c = CONVS[0]; ex = Executor(); b = MemoryBank(); tid = c.sessions[0].turns[0].tid
    assert ex.apply(b, Op("ADD", "record", "x", (tid,)), c.turns, 0)[0]
    assert ex.apply(b, Op("ADD", "record", "x", ("nope",)), c.turns, 0) == (False, "unknown_source")
    assert ex.apply(b, Op("ADD", "record", "x", (tid,), ("img_zzz",)), c.turns, 0)[1] == "image_not_in_source"
    assert ex.apply(b, Op("ADD", "state", "x", (tid,)), c.turns, 0)[1] == "missing_key"
    assert ex.apply(b, Op("DELETE", "record", target=99), c.turns, 0)[1] == "missing_target"
    assert ex.apply(b, Op("DELETE", "state", target=0), c.turns, 0)[1] == "layer_mismatch"


def test_update_keeps_provenance_log_and_df_consistent():
    c = CONVS[0]; ex = Executor(); b = MemoryBank(); tid = c.sessions[0].turns[0].tid
    ex.apply(b, Op("ADD", "record", "alice car red", (tid,), key=("alice", "car")), c.turns, 0)
    ex.apply(b, Op("UPDATE", "record", "alice car blue", (tid,), target=0), c.turns, 1)
    assert b.entries[0].version == 2 and b.log[-1]["before"] == "alice car red"
    assert "red" not in b.df and b.df["blue"] == 1
    ex.apply(b, Op("DELETE", "record", target=0), c.turns, 1)
    assert not b.df and len(b) == 0


def test_bank_copy_is_isolated():
    env = MemoryEnv(k=3); c = CONVS[0]
    b0 = env.new_bank(); b1 = b0.copy()
    env.write_session(b1, c, 0, HEURISTIC.decide_session(c.sessions[0]))
    assert len(b0) == 0 and len(b1) > 0


def test_questions_assigned_to_last_clue_session():
    for c in CONVS:
        for q in c.questions:
            assert q.session == max(c.turns[t].session for t in q.clue_tids)


def test_reference_rule_beats_prompt_manager_on_images():
    env = MemoryEnv(k=3); cs = make_split("e", 8, seed=9)
    assert evaluate(ORACLE, cs, env)["visual"] > evaluate(HEURISTIC, cs, env)["visual"]


def test_source_links_matter_for_compressed_records():
    from memrsi.policy import FixedRuleManager, _rules
    comp = FixedRuleManager(_rules(fact={"record": "COMPRESSED"}, transition={"record": "COMPRESSED"},
                                   correction={"record": "COMPRESSED"}))
    cs = make_split("e", 6, seed=3)
    on = evaluate(comp, cs, MemoryEnv(k=3))["current"]
    off = evaluate(comp, cs, MemoryEnv(k=3, use_source_links=False))["current"]
    assert on > off + 30


def test_sft_teaches_valid_executable_structure():
    rng = np.random.default_rng(0)
    p = sft(TabularManager(), teacher_demos(CONVS, 16, rng))
    assert evaluate(p, CONVS, MemoryEnv(k=3))["rejected_ops"] == 0


def test_credit_router_conserves_advantage():
    opt = HOpt()
    for vc in ("all", "supported"):
        opt.variance_control = vc
        adv, info = route(0.7, [0.2, -0.1, 0.0, 0.4], [True, True, False, True], opt)
        S = [0, 1, 3]
        assert abs(sum(adv[i] for i in S) / len(S) - 0.7) < 1e-9 and info["conserved"] and adv[2] == 0.0


def test_segmentation_groups_non_state_units():
    mk = lambda u, st, rec: UnitDecision(u, f"t{u}", "fact", {"record": rec, "state": st, "history": 0, "old": 0})
    dec = [mk(0, 1, 1), mk(1, 0, 1), mk(2, 0, 2)]
    assert segment(dec, "unit") == [[0], [1], [2]] and segment(dec, "state_change") == [[0], [1, 2]]


def test_revision_schema_is_enforced():
    H = Harness()
    assert apply_revision(H, Revision("t", "h", {"sig.credit_scope": "final"})).sig.credit_scope == "final"
    for bad in ({"sig.credit_scope": "galaxy"}, {"env.hack": 1}):
        try:
            apply_revision(H, Revision("t", "h", bad)); assert False
        except ValueError:
            pass


def test_scgrpo_training_improves_over_sft_and_verification_gate():
    cs = make_split("g", 8, seed=21); env = MemoryEnv(k=3)
    rng = np.random.default_rng(0)
    p = sft(TabularManager(), teacher_demos(cs, 16, rng))
    H = Harness()
    p2 = train(p, p, cs, H, env_for(H), 25, seed=0)
    assert evaluate(p2, cs, env)["overall"] >= evaluate(p, cs, env)["overall"]
    H2 = apply_revision(H, Revision("t", "h", {"sig.credit_granularity": "operation", "sig.credit_scope": "final"}))
    assert verify_revision(env_for, p, H, H2, cs)[0]
    assert verify_revision(env_for, p, H, H, cs) == (False, "no_change")


def test_proposer_uses_diagnosis_and_never_repeats():
    cs = make_split("g", 6, seed=22); H = Harness(); env = MemoryEnv(k=3)
    rng = np.random.default_rng(0)
    p = sft(TabularManager(), teacher_demos(cs, 16, rng))
    D = diagnose(env, p, cs, rng); assert D.n_questions > 0
    tried, seen = set(), []
    pr = RuleProposer()
    for _ in range(30):
        r = pr.propose(D, H, tried)
        if r is None: break
        key = (H.key(), json.dumps(r.patch, sort_keys=True)); assert key not in tried
        tried.add(key); seen.append(r.title)
    assert len(seen) == len(set(seen)) and len(seen) >= 4


def test_llm_path_roundtrip_with_mock_generate():
    c = CONVS[1]; env = MemoryEnv(k=3)
    # mock "LLM": answers with the reference manager's transactions rendered as JSON
    from memrsi.env import compile_unit
    from memrsi.text import perceive
    def gen(prompt, n, temp):
        sid = int(prompt.split("New session ")[1].split(":")[0])
        b = env.new_bank(); ops = []
        for d in ORACLE.decide_session(c.sessions[sid]):
            t = c.sessions[sid].turns[d.unit]; ops += compile_unit(perceive(t), t, d, b, True)
        return [ops_to_json(ops)] * n
    recs = sc_grpo_groups(LLMManager(gen), env, c, G=3)
    assert recs and all(np.isfinite(r["advantage"]) for r in recs)
    assert parse_transaction("garbage")[0].op == "BAD"


def test_sft_export(tmp_path):
    n = export_sft_jsonl(CONVS[:1], ORACLE, MemoryEnv(k=3), str(tmp_path / "sft.jsonl"), random.Random(0))
    row = json.loads(open(tmp_path / "sft.jsonl").readline())
    assert n == len(CONVS[0].sessions) and parse_transaction(row["completion"])[0].op in ("ADD", "UPDATE", "DELETE")
