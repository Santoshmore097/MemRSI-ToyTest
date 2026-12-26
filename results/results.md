MemRSI toy-world results, 8 seeds, test judge score (%), mean ± std

| Stage | Overall | Current | History | Visual |
|---|---|---|---|---|
| Untrained manager (greedy = writes nothing) | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Store every turn as text (RAG-style, no manager) | 78.8 ± 1.3 | 97.6 ± 0.3 | 75.3 ± 5.0 | 0.0 ± 0.0 |
| Prompt-style rule manager (text-only images) | 79.8 ± 1.3 | 100.0 ± 0.0 | 71.5 ± 3.3 | 0.0 ± 0.0 |
|   same, reader WITHOUT source links | 79.8 ± 1.3 | 100.0 ± 0.0 | 71.5 ± 3.3 | 0.0 ± 0.0 |
| MemRSI-Warmup (+SFT) | 74.1 ± 10.4 | 96.1 ± 4.2 | 28.3 ± 37.0 | 25.0 ± 43.3 |
| + standard GRPO (whole-conversation rollouts) | 98.0 ± 5.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 87.5 ± 33.1 |
| + SC-GRPO  (E0, fixed harness H0) | 91.9 ± 7.2 | 99.9 ± 0.2 | 97.3 ± 7.2 | 50.0 ± 50.0 |
|   E0 + matched continuation under H0 | 91.5 ± 6.9 | 99.5 ± 1.1 | 96.9 ± 7.1 | 50.0 ± 50.0 |
|   evolved harness H* trained from SFT (control) | 88.0 ± 10.6 | 100.0 ± 0.0 | 87.5 ± 33.1 | 37.5 ± 48.4 |
| MemRSI (+ Recursive Policy-Harness Evolution) | 98.0 ± 5.4 | 100.0 ± 0.0 | 100.0 ± 0.0 | 87.5 ± 33.1 |
| Reference rule table (ceiling for this toy world) | 95.3 ± 0.7 | 100.0 ± 0.0 | 71.5 ± 3.3 | 100.0 ± 0.0 |

Per-seed retained revisions:
- seed 0: E0 86.3 -> MemRSI 100.0; 1 retained / 7 tried: Per-operation credit measured on the final bank (88.9->100.0)
- seed 1: E0 100.0 -> MemRSI 100.0; 0 retained / 4 tried: 
- seed 2: E0 100.0 -> MemRSI 100.0; 0 retained / 4 tried: 
- seed 3: E0 83.7 -> MemRSI 100.0; 1 retained / 7 tried: Per-operation credit measured on the final bank (88.0->100.0)
- seed 4: E0 95.8 -> MemRSI 100.0; 1 retained / 7 tried: Per-operation credit measured on the final bank (96.3->100.0)
- seed 5: E0 85.8 -> MemRSI 100.0; 1 retained / 7 tried: Per-operation credit measured on the final bank (85.5->100.0)
- seed 6: E0 83.7 -> MemRSI 83.7; 0 retained / 4 tried: 
- seed 7: E0 100.0 -> MemRSI 100.0; 0 retained / 4 tried: 