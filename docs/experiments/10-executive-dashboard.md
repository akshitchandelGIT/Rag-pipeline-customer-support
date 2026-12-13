# M10 Consolidated Executive Dashboard Usage Note

- **Generated Output:** `eval/reports/m10_executive_dashboard.html` (gitignored under `eval/reports/*`)
- **Generator Module:** `src/rag/evaluation/dashboard.py`

## Overview
`eval/reports/m10_executive_dashboard.html` is a standalone, self-contained HTML/SVG dashboard combining M10 evaluation artifacts across:
1. **Baseline:** `eval/reports/m10_baseline/` (M5 embeddings + M6 pgvector retrieval)
2. **Stage 5 (HTTP):** `eval/reports/m10_reranked/` (retired M8 HTTP cross-encoder service)
3. **Stage 6C (Internal):** `eval/reports/m10_stage6c_internal_reranked/` (consolidated in-process `CrossEncoderRerankerClient` run)

All metrics, latencies, security checks, and retrieval examples are computed dynamically from saved JSON/CSV artifacts without accessing PostgreSQL or external CDNs. Unavailable measurements (such as `rerank_ms` on Baseline or absent artifact directories) are explicitly displayed as unavailable rather than `0`.

## Regeneration Command

```bash
# Default paths (Baseline + Stage 5 + Stage 6C internal artifacts)
.venv/bin/python3 -m src.rag.evaluation.dashboard

# Explicit paths
.venv/bin/python3 -m src.rag.evaluation.dashboard \
  --baseline-dir eval/reports/m10_baseline \
  --stage5-dir eval/reports/m10_reranked \
  --stage6b-dir eval/reports/m10_stage6c_internal_reranked \
  --dataset eval/datasets/m9_pdf_eval_v1.json \
  --output eval/reports/m10_executive_dashboard.html
```
