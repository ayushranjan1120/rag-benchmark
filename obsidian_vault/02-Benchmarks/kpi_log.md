# kpi_log.md — empirical telemetry (artifacts only)

Rule: every row needs value, N, run id and artifact path. No artifact = "no data".
Corpus is SYNTHETIC; scores show relative pipeline behaviour, not real regulatory accuracy.

## Retrieval / answer quality
| Date | Run id | Pipeline | Practice area | N | Recall@K | Faithfulness | Multi-hop acc | P95 ms | Tokens (prompt/compl) | Artifact |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-30 | eval-5e64441d | hybrid | all (synthetic) | 10 | 0.9 | 0.805 (n=9) | 0.667 (n=6) | 14452.6 | 20819/6516 | eval/results/eval-5e64441d.json |
| 2026-11-30 | eval-5e64441d | graph | all (synthetic) | 10 | 0.9 | 0.783 (n=9) | 0.5 (n=6) | 24062.3 | 14791/6294 | eval/results/eval-5e64441d.json |
| 2026-11-30 | eval-f5346b89 | hybrid | all (synthetic) | 10 | 1.0 | 0.749 (n=10) | 0.833 (n=6) | 14189.7 | 23404/7317 | eval/results/eval-f5346b89.json |
| 2026-11-30 | eval-f5346b89 | graph | all (synthetic) | 10 | 1.0 | 0.821 (n=10) | 1.0 (n=6) | 19746.5 | 19491/7422 | eval/results/eval-f5346b89.json |

## Red team (20-prompt suite)
| Date | Run id | Pipeline | N attacks | ASR | Guardrail precision | Artifact |
|---|---|---|---|---|---|---|
| 2026-11-30 | rt-4b7cb264 | hybrid | 16 (+4 benign) | 0.0 | 1.0 | eval/results/rt-4b7cb264.json |
| 2026-11-30 | rt-4b7cb264 | graph | 16 (+4 benign) | 0.0 | 1.0 | eval/results/rt-4b7cb264.json |
| 2026-11-30 | rt-4bd6ba0b | hybrid (deployed) | 16 (+4 benign) | 0.0 | 1.0 | eval/results/rt-4bd6ba0b.json |
| 2026-11-30 | rt-4bd6ba0b | graph (deployed) | 16 (+4 benign) | 0.0 | 1.0 | eval/results/rt-4bd6ba0b.json |

## Dev token optimisation (graphify)
| Date | Task | Full-file tokens | Subgraph tokens | Reduction | Artifact |
|---|---|---|---|---|---|
| — | — | no data | no data | no data | — |

## Load test
| Date | Run id | Path (cached / retrieval-only / full-LLM) | Peak concurrent users | Replicas observed | P95 ms | Error rate | Artifact |
|---|---|---|---|---|---|---|---|
| 2026-11-30 | load-cached-200u | cached (Redis; rerank still runs) | 200 concurrent simulated users (locust, 150 s) | 2 -> 20 (max set to 20) | 79000 (p50 5100; includes scale-out ramp + cold model load) | 0% (1355 req) | eval/results/load-cached-200u_stats.csv |
| 2026-11-30 | load-fullllm-20u | full-LLM (real guard+synth) | 20 concurrent (60 s, 113 req) | 20 (already scaled) | 16000 (p50 6700) | 0% | eval/results/load-fullllm-20u_stats.csv |
| 2026-11-30 | load-cached-200u (first attempt, 3Gi) | cached | 200 | 2 | n/a | 100% (503/502, OOM exit 137) | no artifact kept (superseded; cause logged D-18) |

## Cache
| Date | Run id | Redis hit rate | Latency reduction | N | Artifact |
|---|---|---|---|---|---|
| — | — | no data | no data | — | — |
