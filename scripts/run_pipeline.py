#!/usr/bin/env python
"""Run the full MemRSI pipeline over several seeds and write results.json / results.md."""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from memrsi.pipeline import run_seed

ROWS = [("untrained", "Untrained manager (greedy = writes nothing)"),
        ("store_all", "Store every turn as text (RAG-style, no manager)"),
        ("heuristic", "Prompt-style rule manager (text-only images)"),
        ("heuristic_no_source_links", "  same, reader WITHOUT source links"),
        ("sft", "MemRSI-Warmup (+SFT)"),
        ("standard_grpo", "+ standard GRPO (whole-conversation rollouts)"),
        ("sc_grpo_E0", "+ SC-GRPO  (E0, fixed harness H0)"),
        ("matched_continuation", "  E0 + matched continuation under H0"),
        ("fixed_best_harness_from_sft", "  evolved harness H* trained from SFT (control)"),
        ("memrsi", "MemRSI (+ Recursive Policy-Harness Evolution)"),
        ("reference_rule", "Reference rule table (ceiling for this toy world)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--B", type=int, default=20, help="optimiser updates per candidate revision")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", type=int, nargs="*", help="run just these seeds (saved as seed_N.json), then stop")
    ap.add_argument("--aggregate", action="store_true", help="aggregate existing seed_*.json files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = time.time()
    if a.only is not None:
        for sd in a.only:
            r = run_seed(sd, 16, 12, 24, a.rounds, a.B)
            json.dump(r, open(os.path.join(a.out, f"seed_{sd}.json"), "w"), indent=1, default=float)
            print(f"seed {sd} done [{time.time()-t:.0f}s]", flush=True)
        return
    if a.aggregate:
        res = [json.load(open(os.path.join(a.out, f))) for f in sorted(os.listdir(a.out)) if f.startswith("seed_")]
        res.sort(key=lambda r: r["seed"]); a.seeds = len(res)
    else:
        with Pool(max(1, min(a.seeds, os.cpu_count() or 1))) as pool:
            res = pool.starmap(run_seed, [(s, 16, 12, 24, a.rounds, a.B) for s in range(a.seeds)])
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=float)
    ms = lambda k, f="overall": (np.mean([r[k][f] for r in res]), np.std([r[k][f] for r in res]))
    lines = [f"MemRSI toy-world results, {a.seeds} seeds, test judge score (%), mean ± std", "",
             "| Stage | Overall | Current | History | Visual |", "|---|---|---|---|---|"]
    for k, label in ROWS:
        cells = [f"{ms(k, f)[0]:.1f} ± {ms(k, f)[1]:.1f}" for f in ("overall", "current", "history", "visual")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Per-seed retained revisions:"]
    for r in res:
        kept = [x for x in r["attempts"] if x["decision"] == "retained"]
        lines.append(f"- seed {r['seed']}: E0 {r['sc_grpo_E0']['overall']:.1f} -> MemRSI {r['memrsi']['overall']:.1f}; "
                     f"{len(kept)} retained / {len(r['attempts'])} tried: " +
                     "; ".join(f"{x['title']} ({x['v_parent']:.1f}->{x['v_child']:.1f})" for x in kept))
    open(os.path.join(a.out, "results.md"), "w").write("\n".join(lines))
    print("\n".join(lines)); print(f"\n[{time.time()-t:.0f}s]")


if __name__ == "__main__":
    main()
