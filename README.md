# MemRSI — runnable reference implementation

Implementation of the three components of **"MemRSI: Learning Self-Improving Memory Agents via Recursive
Policy–Harness Evolution"** (Liu, Wei et al., Meta AI, arXiv 2611.36706), built so the *whole loop runs on a
CPU in minutes*. Read "What is and isn't faithful" before comparing numbers with the paper.

```
memrsi/
  text.py, schema.py, data.py   synthetic multi-session, multimodal conversations with delayed dependencies
  bank.py                       (1) Structured source-linked Memory Bank: State / History / Records,
                                    validating Executor (ADD/UPDATE/DELETE/NOOP), provenance log
  env.py, reader.py, actions.py (1) Memory Environment: write path (M_t = Execute(M_{t-1}, a_t)),
                                    frozen retriever -> source-link resolution -> answer agent -> judge
  policy.py                     memory manager pi_theta (tabular stand-in) + prompt-style / reference managers
  train.py                      (2) Initial memory policy training: environment-generated SFT + SC-GRPO
  harness.py, credit.py         (3) Harness H=(H_mem,H_sig,H_opt), schema-validated revisions, credit router
  evolution.py                  (3) Diagnosis from traces, proposer, verification, Algorithm 1 loop
  llm.py                        bridge to a real LLM manager: paper prompts, JSON transaction parser,
                                backend-agnostic SC-GRPO group collector, SFT JSONL exporter
  pipeline.py                   one seed end-to-end + the paper's controls
scripts/run_pipeline.py         multi-seed runner -> results/results.{json,md}
tests/test_memrsi.py            14 tests (executor, provenance, credit conservation, gate, LLM path, ...)
```

## Run
```bash
pip install numpy pytest
python -m pytest -q tests                                   # 14 tests, ~2 s
python scripts/run_pipeline.py --only 0 1 2 --out results   # ~1-4 min per seed on 1 core
python scripts/run_pipeline.py --aggregate --out results    # table over all seed_*.json
```

## How each paper component maps to code

**1. Structured source-linked memory** (`bank.py`, `env.py`, `reader.py`). `M_t = (State, History, Records)`.
State holds what is true now and is superseded in place; History keeps the dated chain; Records are atomic
entries. Every entry stores its source turn ids (and optional image ids) and the op that wrote it; every applied
op is logged with the text it replaced. The Executor validates op type, layer, targets, source references and
that attached images exist in the cited sources, and rejects the rest (rejections feed `R_fmt`). At question
time the reader retrieves entries and **resolves their source links to the original dialogue rounds**, so a
compressed entry that dropped a value is still answerable; an entry that dropped an image's *name* is not
retrievable at all (the paper's Fig. 12/13 failure). Because execution is deterministic, "remove an operation,
replay the rest, see if the answer changes" is a real primitive (`env.write_session(..., drop=units)`).

**2. Initial memory policy training** (`train.py`). (a) SFT on environment-generated, *executable* teacher
transactions (cross-entropy on decisions only). The teacher is deliberately biased (generic image captions,
stores chatter, overwrites originals), so SFT teaches valid structure, not the optimum. (b) **SC-GRPO**: for a
session `s_t`, G rollouts start from the *same* prior bank `M_{t-1}`, each runs on a private copy, is scored on the
questions whose last supporting clue is in `s_t`, `R_j = R_QA − R_fmt + λ_img R_img`, group-standardised
(Eq. 5–6), then a clipped GRPO objective with KL to the round-start policy. Whole-conversation GRPO is included
as the control.

**3. Recursive policy–harness evolution** (`harness.py`, `credit.py`, `evolution.py`). `H = (H_mem, H_sig, H_opt)`.
Each round: diagnose the current manager's failures by tracing wrong answers through entries → ops → sources
(causes + whether the responsible write was in an *earlier* session); the proposer returns one bounded patch;
it is verified (schema, activation, finite signal, credit conservation) *before* training; the manager trains B
updates under `H'`; `(θ', H')` is kept only if validation improves (Eq. 9–10). Revisions available: per-operation
leave-one-out credit, credit measured on the final bank, state-change segmentation, supported-only variance
control, unsupported-span fallback, plus the memory-side `H_mem` revisions (reward-time retrieval k, extra links).

## Results (this toy world, 8 seeds, held-out test conversations, judge score %)

| Stage | Overall | Current | History | Visual |
|---|---|---|---|---|
| Untrained manager (greedy writes nothing) | 0.0 ± 0.0 | 0.0 | 0.0 | 0.0 |
| Store every turn as text (RAG-style) | 78.8 ± 1.3 | 97.6 | 75.3 | 0.0 |
| Prompt-style rule manager (images as text) | 79.8 ± 1.3 | 100.0 | 71.5 | 0.0 |
| MemRSI-Warmup (+SFT) | 74.1 ± 10.4 | 96.1 | 28.3 | 25.0 |
| + standard GRPO (whole-conversation rollouts) | 98.0 ± 5.4 | 100.0 | 100.0 | 87.5 |
| + SC-GRPO, fixed harness (E0) | 91.9 ± 7.2 | 99.9 | 97.3 | 50.0 |
| E0 + matched continuation under H0 | 91.5 ± 6.9 | 99.5 | 96.9 | 50.0 |
| evolved harness H* trained from SFT (control) | 88.0 ± 10.6 | 100.0 | 87.5 | 37.5 |
| **MemRSI (E0 + recursive evolution)** | **98.0 ± 5.4** | 100.0 | 100.0 | 87.5 |

What the run does and does not support:
- **Recursive evolution beats continued training.** In 4 of the 5 seeds where E0 had headroom, evolution
  retained a revision and reached 100 (+4 to +16 points); matched continuation under the initial harness added
  nothing (91.9 → 91.5). The retained revision was, every time, *per-operation credit measured on the final bank*
  — the toy's images are only asked about sessions later, so a session-level reward can't see the value of naming
  them. This echoes the paper's finding that effective revisions refine credit assignment.
- **The evolved harness is not a better fixed recipe.** Training it from SFT with the same update count (88.0)
  is worse than E0, matching the paper's "harness is useful because it co-evolves" control.
- **Not reproduced: SC-GRPO > standard GRPO.** Here standard GRPO ties MemRSI (98.0). The manager has ~30 tabular
  parameters, so long noisy trajectories don't hurt it the way they hurt an LLM. Treat the SC-GRPO design as
  implemented and unit-tested, not as validated by these numbers.
- **One seed failed (seed 6).** The image decision had collapsed onto the generic caption, so the right option was
  almost never sampled in a group of 6 and no revision could help (an exploration limit). Three seeds were already
  at 100 at E0 and had nothing to gain.
- `H_mem` revisions (larger reward-time k, extra source links) were proposed but never retained, consistent with
  the paper's report that memory-side revisions did not help.

## What is and isn't faithful
- **Faithful:** the loop structure, State/History/Records + provenance, executor validation, SC-GRPO group
  construction and advantage/clipping/KL, credit conservation (Eq. 11), verification-then-train-then-gate
  (Alg. 1), matched-continuation and fixed-evolved-harness controls, frozen evaluation read path.
- **Substituted:** the manager is a tabular softmax policy over per-turn operation choices; the retriever,
  answer agent and judge are deterministic (token-overlap, regex reader, F1); the data is synthetic; the
  proposer is a rule-based mapping from the failure report to revisions (`LLMProposer` shows the LLM interface);
  harness revisions are declarative config patches, not code edits. Paper benchmarks (Mem-Gallery, MemEye,
  LoCoMo, …) and 4B–27B models are **not** reproduced; none of the paper's numbers should be compared to these.
- **Design choice that drives the evolution result:** the generator makes image questions delayed on purpose
  (to mirror the paper's delayed-value analysis), so a "final-bank credit" revision is expected to matter.
- The toy world is solvable with only Records (State/History are redundant here), so no layer ablation is claimed.

## Using a real LLM manager (`llm.py`, not run against a hosted model)
`export_sft_jsonl` writes `{prompt, completion}` SFT pairs from the environment; `sc_grpo_groups(LLMManager(generate),
env, conv, G)` returns `{prompt, completion, reward, advantage}` rows for any GRPO trainer (TRL / verl / OpenRLHF);
`LLMProposer(generate)` proposes harness patches from the diagnosis report. Only a mock `generate` is tested.
