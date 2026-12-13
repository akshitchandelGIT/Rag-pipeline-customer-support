# Experiments

Create one concise Markdown report for each meaningful retrieval experiment or evaluation run. Include configuration, dataset/sample, queries, results, error analysis, and next action. Link reports from this index.

## Experiment & Diagnostic Index
- [m1_recon_scanner.py](m1_recon_scanner.py) — Milestone M1 standalone Python 3 reconnaissance scanner used to audit raw corpus documents prior to chunking/ingestion design (findings recorded in [../DATASET_RECON.md](../DATASET_RECON.md)).
- [07-baseline-retrieval-evaluation.md](07-baseline-retrieval-evaluation.md) — Milestone M7 baseline retrieval quality (`K=1,3,5,10,20`), descriptive latency telemetry, qualitative error analysis, and Mode A/B multi-tenant security evaluation report.
- [08-reranking-evaluation.md](08-reranking-evaluation.md) — Milestone M8 comparative evaluation (M7 vs. reranked Mode B, `Top-3/5/7/10` trade-offs, `candidate_k=20` boundary analysis, 7 attention-query investigation, `15/15` security pass, and CPU latency telemetry).
- [10-executive-dashboard.md](10-executive-dashboard.md) — Usage & regeneration guide for the consolidated self-contained M10 Executive Dashboard (`eval/reports/m10_executive_dashboard.html`).
