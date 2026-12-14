# Experiments

Create one concise Markdown report for each meaningful retrieval experiment or evaluation run. Include configuration, dataset/sample, queries, results, error analysis, and next action. Link reports from this index.

## Experiment & Diagnostic Index
- [m1_recon_scanner.py](m1_recon_scanner.py) — Milestone M1 standalone Python 3 reconnaissance scanner used to audit raw corpus documents prior to chunking/ingestion design (findings recorded in [../DATASET_RECON.md](../DATASET_RECON.md)).
- [07-baseline-retrieval-evaluation.md](07-baseline-retrieval-evaluation.md) — Milestone M7 baseline retrieval quality (`K=1,3,5,10,20`), descriptive latency telemetry, qualitative error analysis, and Mode A/B multi-tenant security evaluation report.
- [08-reranking-evaluation.md](08-reranking-evaluation.md) — Milestone M8 comparative evaluation (M7 vs. reranked Mode B, `Top-3/5/7/10` trade-offs, `candidate_k=20` boundary analysis, 7 attention-query investigation, `15/15` security pass, and CPU latency telemetry).
- [10-executive-dashboard.md](10-executive-dashboard.md) — Usage & regeneration guide for the consolidated self-contained M10 Executive Dashboard (`eval/reports/m10_executive_dashboard.html`).
- [11-exp1-postgresql-fts-evaluation.md](11-exp1-postgresql-fts-evaluation.md) — Experiment 1: PostgreSQL Full-Text Search (`tsvector` + GIN expression index, `websearch_to_tsquery`) vs. dense retrieval on isolated port-`5436` copies of M7 & M10.
- [12-exp2-rrf-evaluation.md](12-exp2-rrf-evaluation.md) — Experiment 2: Deterministic Reciprocal Rank Fusion (`query_hybrid`, `k_rrf` & weight sweeps) vs. Dense-only and FTS-only on isolated port-`5436` copies of M7 & M10.
- [13-exp3-candidate-k-evaluation.md](13-exp3-candidate-k-evaluation.md) — Experiment 3: Stage-1 `candidate_k` (`10..50`) sweep with `CrossEncoderRerankerClient` across Dense-only and RRF (`k_rrf=20`, `1:1`) on isolated port-`5436` copies of M7 & M10.
- [14-exp4-reranker-latency-optimization.md](14-exp4-reranker-latency-optimization.md) — Experiment 4: `CrossEncoderRerankerClient` latency optimization (single-pass tokenization, length-bucketed mini-batching, `batch_size` / thread sweeps, and optional dynamic INT8) on RRF `k=15` and `k=20`.
- [15-exp5-structure-aware-chunking.md](15-exp5-structure-aware-chunking.md) — Experiment 5: Level-1 structure-aware chunking (`overlap=0`, `<=256` WP) for M3 Markdown (small H3 sibling coalescing, list atomicity) and M9 PDFs (`structure_aware_v2`: cross-page continuity, header folding, pre-table stub removal) with curated before/after samples (`exp5_representative_samples.json`).
- [16-exp6-pdf-overlap-optimization.md](16-exp6-pdf-overlap-optimization.md) — Experiment 6: PDF Level-2 WordPiece overlap (`0, 50, 80, 100` tokens) on top of Exp 5 Level 1 (`w256` vs `w180` window sweep, duplicate retrieval, storage, latency, and `50`-WP overlap recommendation).
- [17-exp7-combined-validation.md](17-exp7-combined-validation.md) — Experiment 7 (Phase C Final Validation): Combined Phase A + Phase B winners vs. Dense-only controls & preserved M7/M8/M10 baselines (`14` read-only runs on port `5436`, `29/29` Mode A security pass).
