# Experiment 3: `candidate_k` Optimization Evaluation

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB:** `127.0.0.1:5436` (`rag_fts_test_db`, `rag_fts_m7_db`, `rag_fts_m10_db`, PostgreSQL `default_transaction_read_only=on`) — ports `5434` (M7) and `5435` (M9/M10) left completely untouched; Experiment 1 (`eval/reports/exp1_fts/`) and Experiment 2 (`eval/reports/exp2_rrf/`) artifacts preserved  
**Evaluation Runner:** [scripts/run_exp3_candidate_k_evaluation.py](../../scripts/run_exp3_candidate_k_evaluation.py)  
**Test Suite:** [tests/test_exp3_candidate_k.py](../../tests/test_exp3_candidate_k.py) (`5/5` passed)  
**Summary JSON:** [eval/reports/exp3_candidate_k/exp3_candidate_k_summary.json](../../eval/reports/exp3_candidate_k/exp3_candidate_k_summary.json)

---

## 1. Objective & Implementation Summary

Identify the smallest practical Stage-1 `candidate_k` (`{10, 15, 20, 30, 40, 50}`) that preserves Stage-2 retrieval quality while minimizing CPU cross-encoder reranking latency (`cross-encoder/ms-marco-MiniLM-L-6-v2`) across **Dense-only** (`PgVectorStore.query_similar`) and **RRF** (`PgVectorStore.query_hybrid`, provisionally locked at `k_rrf = 20`, `dense_weight = 1.0`, `lexical_weight = 1.0`).

- **Safe Cutoff Adaptation ([src/rag/evaluation/runner.py](../../src/rag/evaluation/runner.py), [src/rag/evaluation/__init__.py](../../src/rag/evaluation/__init__.py)):**
  - Added `resolve_valid_eval_cutoffs(candidate_k, requested_k_values=VALID_K_VALUES)` to filter out cutoffs `K > candidate_k`.
  - When `candidate_k < 20` (`k=10` and `k=15`), evaluation runs with `k_values=(1, 3, 5, 10)` rather than reporting `@20` metrics as comparable (`@20` is marked `N/A`). For `candidate_k in {20, 30, 40, 50}`, all `VALID_K_VALUES = (1, 3, 5, 10, 20)` are evaluated.
  - `RetrievalEvaluator.__init__` continues to enforce `candidate_k >= max(k_values)` whenever a reranker is attached.
- **Security & Cross-Encoder Invariants Preserved:**
  - Every SQL query (Dense and both RRF branches) continues to apply `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` inside PostgreSQL RLS transaction scope before `LIMIT` and Stage-2 reranking.
  - Cross-encoder internals (`CrossEncoderRerankerClient`), chunking, overlap, structure-aware parsing, frozen datasets (`eval/datasets/kb_eval_v1.json`, `eval/datasets/m9_pdf_eval_v1.json`), and historical reports remain untouched.

---

## 2. Evaluation Results (`READ ONLY` on `127.0.0.1:5436`)

### 2.1 M7 Corpus (`eval/datasets/kb_eval_v1.json`, `28` queries / `45` expected chunks / `15` Mode A security checks, `113` chunks on `5436/rag_fts_m7_db`)

| Mode | `candidate_k` | Cutoffs | HR@1 | HR@5 | HR@20 | Rec@5 | Rec@10 | Rec@20 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Stage-1 Pool Cov | Cands (min/mean/max) | `rerank_ms` (mean / p50 / p95) | `total_ms` (mean / p50 / p95) | Weak Cases | Sec |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense** | `10` | `[1,3,5,10]` | `0.7143` | `0.9286` | `N/A` | `0.8512` | `0.9464` | `N/A` | `0.2643` | `0.8095` | `0.7936` | `0.8929` | `43/45` (`0.9556`) | `10 / 10.0 / 10` | `378.60 / 349.71 / 606.10` | `401.39 / 373.26 / 627.92` | `9` | `15/15` |
| **Dense** | `15` | `[1,3,5,10]` | `0.7143` | `0.9286` | `N/A` | `0.8512` | `0.9464` | `N/A` | `0.2643` | `0.8095` | `0.7936` | `0.8929` | `43/45` (`0.9556`) | `15 / 15.0 / 15` | `457.62 / 460.51 / 614.43` | `475.55 / 476.40 / 631.28` | `9` | `15/15` |
| **Dense** | `20` | `[1,3,5,10,20]` | `0.7143` | `0.9286` | `0.9643` | `0.8512` | `0.9643` | `0.9643` | `0.2643` | `0.8095` | `0.7936` | `0.8929` | `44/45` (`0.9778`) | `20 / 20.0 / 20` | `634.22 / 624.79 / 849.69` | `652.30 / 640.32 / 883.33` | `9` | `15/15` |
| **Dense** | `30` | `[1,3,5,10,20]` | `0.7143` | **`0.9643`** | **`1.0000`** | **`0.8869`** | `0.9643` | **`1.0000`** | **`0.2714`** | **`0.8214`** | **`0.8115`** | **`0.9286`** | **`45/45`** (`1.0000`) | `22 / 27.14 / 30` | `834.49 / 878.90 / 1119.12` | `852.18 / 896.47 / 1135.45` | `9` | `15/15` |
| **Dense** | `40` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `1.0000` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `45/45` (`1.0000`) | `22 / 33.57 / 40` | `956.54 / 1117.00 / 1300.86` | `973.21 / 1134.58 / 1316.91` | `9` | `15/15` |
| **Dense** | `50` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `1.0000` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `45/45` (`1.0000`) | `22 / 38.57 / 50` | `1236.74 / 1327.61 / 1936.95` | `1257.28 / 1347.05 / 1963.65` | `9` | `15/15` |
| **RRF** | **`10`** | `[1,3,5,10]` | `0.7143` | **`0.9643`** | `N/A` | **`0.9048`** | **`0.9821`** | `N/A` | **`0.2786`** | **`0.8214`** | **`0.8199`** | **`0.9524`** | `44/45` (`0.9778`) | `10 / 10.0 / 10` | **`264.69 / 259.67 / 345.20`** | **`291.90 / 284.58 / 374.93`** | **`8`** | `15/15` |
| **RRF** | `15` | `[1,3,5,10]` | `0.7143` | `0.9643` | `N/A` | `0.8869` | `0.9643` | `N/A` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `44/45` (`0.9778`) | `15 / 15.0 / 15` | `406.10 / 403.94 / 500.86` | `433.65 / 431.00 / 536.26` | `9` | `15/15` |
| **RRF** | `20` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `0.9821` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `44/45` (`0.9778`) | `20 / 20.0 / 20` | `539.71 / 537.52 / 677.39` | `568.72 / 565.77 / 708.23` | `9` | `15/15` |
| **RRF** | `30` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `1.0000` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | **`45/45`** (`1.0000`) | `22 / 27.14 / 30` | `786.68 / 828.12 / 1061.15` | `815.15 / 854.62 / 1090.78` | `9` | `15/15` |
| **RRF** | `40` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `1.0000` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `45/45` (`1.0000`) | `22 / 33.57 / 40` | `1046.10 / 1155.68 / 1574.63` | `1076.12 / 1186.51 / 1611.81` | `9` | `15/15` |
| **RRF** | `50` | `[1,3,5,10,20]` | `0.7143` | `0.9643` | `1.0000` | `0.8869` | `0.9643` | `1.0000` | `0.2714` | `0.8214` | `0.8115` | `0.9286` | `45/45` (`1.0000`) | `22 / 38.57 / 50` | `1200.85 / 1429.40 / 1749.16` | `1231.03 / 1458.92 / 1802.86` | `9` | `15/15` |

### 2.2 M10 PDF Corpus (`eval/datasets/m9_pdf_eval_v1.json`, `22` queries / `37` expected chunks / `14` Mode A security checks, `71` chunks on `5436/rag_fts_m10_db`)

| Mode | `candidate_k` | Cutoffs | HR@1 | HR@5 | HR@20 | Rec@5 | Rec@10 | Rec@20 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Stage-1 Pool Cov | Cands (min/mean/max) | `rerank_ms` (mean / p50 / p95) | `total_ms` (mean / p50 / p95) | Weak Cases | Sec |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense** | `10` | `[1,3,5,10]` | `0.9545` | `1.0000` | `N/A` | `0.9545` | `0.9773` | `N/A` | `0.3182` | `0.9773` | `0.9290` | `0.9621` | `36/37` (`0.9730`) | `10 / 10.0 / 10` | `350.72 / 334.97 / 459.50` | `369.22 / 354.64 / 476.06` | `2` | `14/14` |
| **Dense** | **`15`** | `[1,3,5,10]` | `0.9545` | `1.0000` | `N/A` | **`0.9773`** | **`1.0000`** | `N/A` | **`0.3273`** | `0.9773` | **`0.9518`** | **`0.9848`** | **`37/37`** (`1.0000`) | `13 / 14.64 / 15` | `582.43 / 562.35 / 764.21` | `602.94 / 580.83 / 787.69` | `1` | `14/14` |
| **Dense** | `20` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 17.82 / 20` | `677.78 / 669.96 / 850.84` | `697.03 / 689.38 / 874.36` | `1` | `14/14` |
| **Dense** | `30` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 23.36 / 30` | `971.70 / 1061.49 / 1651.25` | `993.50 / 1079.13 / 1687.93` | `1` | `14/14` |
| **Dense** | `40` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 25.41 / 40` | `962.70 / 1062.99 / 1610.40` | `981.38 / 1081.25 / 1627.58` | `1` | `14/14` |
| **Dense** | `50` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 25.95 / 43` | `1027.62 / 1077.31 / 1777.96` | `1047.20 / 1095.85 / 1804.33` | `1` | `14/14` |
| **RRF** | **`10`** | `[1,3,5,10]` | `0.9545` | `1.0000` | `N/A` | **`0.9773`** | **`1.0000`** | `N/A` | **`0.3273`** | **`0.9773`** | **`0.9518`** | **`0.9848`** | **`37/37`** (`1.0000`) | `10 / 10.0 / 10` | **`387.38 / 362.28 / 523.89`** | **`418.16 / 391.57 / 578.08`** | **`1`** | `14/14` |
| **RRF** | `15` | `[1,3,5,10]` | `0.9545` | `1.0000` | `N/A` | `0.9773` | `1.0000` | `N/A` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 14.64 / 15` | `568.81 / 542.24 / 798.02` | `599.36 / 570.73 / 824.85` | `1` | `14/14` |
| **RRF** | `20` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 17.82 / 20` | `717.22 / 701.91 / 991.92` | `755.34 / 736.70 / 1029.47` | `1` | `14/14` |
| **RRF** | `30` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 23.36 / 30` | `787.06 / 939.85 / 1051.16` | `814.40 / 966.37 / 1084.80` | `1` | `14/14` |
| **RRF** | `40` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 25.41 / 40` | `854.41 / 968.69 / 1372.94` | `881.80 / 993.65 / 1407.82` | `1` | `14/14` |
| **RRF** | `50` | `[1,3,5,10,20]` | `0.9545` | `1.0000` | `1.0000` | `0.9773` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9518` | `0.9848` | `37/37` (`1.0000`) | `13 / 25.95 / 43` | `880.65 / 975.25 / 1464.25` | `908.51 / 1000.25 / 1497.55` | `1` | `14/14` |

*(Latency `embed_ms` mean was `12.5–18.3 ms` on M7 and `13.4–23.0 ms` on M10; `db_ms` mean was `3.6–4.5 ms` for Dense and `13.7–16.0 ms` for RRF.)*

---

## 3. Quality vs. Latency Trade-off & Separate Recommendations

1. **RRF (`k_rrf = 20`, `1:1`) + Cross-Encoder — Recommend `candidate_k = 10` (or `15` as conservative recall buffer):**
   - **Why `candidate_k = 10` wins on latency AND quality:** Compared against the current baseline (**Dense `k=20`**), **RRF `k=10`** reduces `rerank_p50` by **-58.4%** on M7 (`624.79 ms -> 259.67 ms`; `total_p50`: `640.32 ms -> 284.58 ms`, **-55.6%**) and by **-45.9%** on M10 (`669.96 ms -> 362.28 ms`; `total_p50`: `689.38 ms -> 391.57 ms`, **-43.2%**).
   - **M10 quality:** Already hits the exact M10 plateau at `k=10` (`Pool=37/37`, `HR@5=1.0000`, `Rec@5=0.9773`, `Rec@10=1.0000`, `MRR@5=0.9773`, `nDCG@5=0.9518`, `1` weak case `M10-ORGA-011`).
   - **M7 quality:** At `k=10`, RRF achieves the **highest top-5 / top-10 quality of the entire sweep** (`Rec@5=0.9048`, `Rec@10=0.9821`, `Prec@5=0.2786`, `nDCG@5=0.8199`, `Pass@5=0.9524`, `8` weak cases, `EVAL-ORGB-012` resolved). Excluding ranks `#11–#20` prevents lower-ranked boilerplate from displacing a relevant secondary chunk during Stage-2 scoring, though `1` secondary M7 chunk remains outside the 10-item pool (`Pool=44/45`; `k=30` reaches `45/45` at `rerank_p50=828.12 ms`).
   - **Conservative alternative:** If production corpora grow and a modest recall buffer above 10 is preferred, **`candidate_k = 15`** still cuts `rerank_p50` by **-35.3%** on M7 (`403.94 ms`) and **-19.1%** on M10 (`542.24 ms`) vs Dense `k=20`, while keeping `HR@5=0.9643`, `MRR@5=0.8214` (M7) and `100%` pool coverage (M10).

2. **Dense-Only + Cross-Encoder — Recommend `candidate_k = 30` for recall priority (or keep `candidate_k = 20` / drop to `15` only if M7 tail miss is acceptable):**
   - **Why Dense differs from RRF:** Without lexical signals, Dense-only at `k=10, 15, 20` on M7 misses `EVAL-ORGB-011` (`HR@5=0.9286`, `Rec@5=0.8512`, `MRR@5=0.8095`). Only at **`k=30`** does Dense reach full M7 Stage-1 coverage (`45/45`, `HR@5=0.9643`, `Rec@5=0.8869`, `HR@20=1.0000`, `Rec@20=1.0000`, `nDCG@5=0.8115`), matching RRF's `k=15..30` `@5` numbers.
   - **Cost:** Raising Dense `k=20 -> k=30` increases `rerank_p50` by **+40.7%** on M7 (`624.79 ms -> 878.90 ms`) and **+58.4%** on M10 (`669.96 ms -> 1061.49 ms`). `k=40` and `k=50` add zero quality gain on either corpus while inflating `rerank_p50` past `1.06–1.43 s`.
   - **Contrast on M10 alone:** On M10, Dense already reaches its quality plateau at `k=15` (`37/37` pool, `rerank_p50=562.35 ms`, `-16.1%` vs `k=20`), whereas `k=10` drops `M10-ORGA-001` (`Rec@5 0.9773 -> 0.9545`).

---

## 4. Limitations & Caveats

1. **Corpus size ceiling at `k >= 30`:** Authorized per-org/per-tier partitions in `rag_fts_m7_db` (113 total chunks) and `rag_fts_m10_db` (71 total chunks) cap `actual_candidate_count` below the nominal limit (`22–38.57` mean on M7 and `13–25.95` mean / `43` max on M10). In larger production tenants, `rerank_p95` at `k=30..50` will scale linearly up to the full `k` rather than saturating early.
2. **CPU Cross-Encoder Variance:** Single-machine CPU cross-encoder timings exhibit normal run-to-run variance (`~5–15%`), which explains minor latency fluctuations when actual candidate counts flatten (`M10` Dense `k=30` vs `k=40`).
3. **Dataset Evaluation Cutoff Trade-off:** Because `k=10` and `k=15` cannot supply `20` items, `@20` metrics are intentionally omitted via `resolve_valid_eval_cutoffs()`; Stage-1 pool coverage (`44/45` vs `45/45` on M7, `37/37` on M10) is tracked explicitly alongside `@1/@3/@5/@10`.
