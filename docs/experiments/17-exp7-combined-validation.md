# Experiment 7: Combined End-to-End Validation (Selected Phase A + Phase B Winners)

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Roadmap Scope Verification:** Per the approved 7-experiment milestone plan (`Exp 1 -> Exp 7`), Experiment 7 is **Phase C — Combined End-to-End Validation**, evaluating the combined selected retrieval winners (Phase A: PostgreSQL FTS + pgvector Hybrid RRF `k_rrf=20, 1:1`, `candidate_k ∈ {10, 15}`, `CrossEncoderRerankerClient` `opt_fp32_bs8`) on top of the selected chunking winners (Phase B: M3 structure-aware chunking `coalesce_small_h3=True`, M9 PDF `structure_aware_v2=True` with `level2_window_tokens=256`, `prose_overlap_tokens=50`), directly compared against the preserved original M7/M8 and M9/M10 baselines and Dense-only controls.  
**Isolated Test Infrastructure (`127.0.0.1:5436`, `READ ONLY`):** Queried existing `rag_fts_m7_db` (`113` chunks), `rag_fts_m10_db` (`71` chunks), `rag_exp5_m7_db` (`99` chunks), and `rag_exp6_w256_ov50_db` (`51` chunks) with `default_transaction_read_only=on`; ports `5434` (M7) & `5435` (M9/M10) and all Exp 1–6 DBs/reports untouched.  
**Runner & Artifacts:** [scripts/run_exp7_combined_validation.py](../../scripts/run_exp7_combined_validation.py), [exp7_combined_validation_summary.json](../../eval/reports/exp7_combined_validation/exp7_combined_validation_summary.json), [comparison_table.csv](../../eval/reports/exp7_combined_validation/comparison_table.csv), [exp7_representative_queries.json](../../eval/reports/exp7_combined_validation/exp7_representative_queries.json)  
**Test Suite:** [tests/test_exp7_combined_validation.py](../../tests/test_exp7_combined_validation.py)  
**Senior Visual Report:** [docs/reports/RAG_Retrieval_Optimization_Report.html](../reports/RAG_Retrieval_Optimization_Report.html)

---

## 1. End-to-End Matrix Comparison (`127.0.0.1:5436`)

### 1.1 M7 Markdown (`eval/datasets/kb_eval_v1.json`, `28` Queries, `15` Security Checks)

| Variant | Chunks (`Mean WP`) | HR@1 | HR@5 | Rec@5 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Dup5 | Rerank p50 / p95 | Total p50 / p95 | Weak | Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_dense_s1` (M7 Baseline Stage-1) | `113` (`91.7`) | `0.6071` | `0.8571` | `0.7798` | `0.2500` | `0.6976` | `0.6922` | `0.8095` | `0.0000` | `—` | `18.77 / 24.62 ms` | `12` | `15/15` |
| `orig_dense_ce_k20_base` (M8 Anchor) | `113` (`91.7`) | `0.7143` | `0.9286` | `0.8512` | `0.2643` | `0.8095` | `0.7936` | `0.8929` | `0.0000` | `551.25 / 680.88 ms` | `569.73 / 700.48 ms` | `9` | `15/15` |
| `opt_chunks_dense_s1` (Phase B + Dense S1) | `99` (`102.9`) | `0.6429` | `0.9286` | `0.8214` | `0.2571` | `0.7423` | `0.7213` | `0.8274` | `0.0143` | `—` | `16.10 / 21.75 ms` | `11` | `15/15` |
| `opt_chunks_dense_ce_k15` (Dense Control) | `99` (`102.9`) | `0.7500` | `0.9643` | `0.9048` | `0.2857` | `0.8423` | `0.8325` | `0.9345` | `0.0286` | `284.94 / 369.36 ms` | `299.77 / 384.13 ms` | `7` | `15/15` |
| `combined_rrf_s1` (Phase A+B Stage-1) | `99` (`102.9`) | `0.7143` | `1.0000` | `0.9345` | `0.2929` | `0.8375` | `0.8319` | `0.9643` | `0.0000` | `—` | `26.51 / 34.28 ms` | `6` | `15/15` |
| **`combined_rrf_k10_opt` [Latency Opt]** | **`99`** (`102.9`) | **`0.7500`** | **`1.0000`** | **`0.9405`** | **`0.2929`** | **`0.8512`** | **`0.8478`** | **`0.9702`** | `0.0214` | **`188.64 / 283.29 ms`** | **`214.77 / 308.99 ms`** | `7` | `15/15` |
| **`combined_rrf_k15_opt` [Recall Buf]** | **`99`** (`102.9`) | **`0.7500`** | **`1.0000`** | **`0.9405`** | **`0.2929`** | **`0.8512`** | **`0.8478`** | **`0.9702`** | `0.0286` | `299.18 / 381.70 ms` | `326.37 / 406.10 ms` | `7` | `15/15` |

### 1.2 M10 PDFs (`eval/datasets/m9_pdf_eval_v1.json`, `22` Queries, `14` Security Checks)

| Variant | Chunks (`Mean WP`) | HR@1 | HR@5 | Rec@5 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Dup5 | Rerank p50 / p95 | Total p50 / p95 | Weak | Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_dense_s1` (M10 Baseline Stage-1) | `71` (`100.1`) | `0.8182` | `1.0000` | `0.9545` | `0.3182` | `0.9015` | `0.8261` | `0.9545` | `0.0818` | `—` | `19.69 / 22.56 ms` | `3` | `14/14` |
| `orig_dense_ce_k20_base` (Stage 6C Anchor) | `71` (`100.1`) | `0.9545` | `1.0000` | `0.9773` | `0.3273` | `0.9773` | **`0.9518`** | `0.9848` | `0.0545` | `554.19 / 695.69 ms` | `569.82 / 710.59 ms` | `1` | `14/14` |
| `opt_chunks_dense_s1` (Phase B + Dense S1) | `51` (`127.4`) | `0.8182` | `1.0000` | `0.9545` | `0.2727` | `0.9015` | `0.8489` | `0.9545` | `0.0364` | `—` | `18.47 / 23.87 ms` | `3` | `14/14` |
| `opt_chunks_dense_ce_k15` (Dense Control) | `51` (`127.4`) | `0.9545` | `1.0000` | `1.0000` | `0.2909` | `0.9773` | `0.9394` | `1.0000` | `0.0273` | `325.12 / 472.45 ms` | `340.91 / 487.40 ms` | `0` | `14/14` |
| `combined_rrf_s1` (Phase A+B Stage-1) | `51` (`127.4`) | `0.8636` | `1.0000` | `0.9773` | `0.2818` | `0.9318` | `0.9080` | `1.0000` | `0.0273` | `—` | `25.02 / 33.62 ms` | `1` | `14/14` |
| **`combined_rrf_k10_opt` [Latency Opt]** | **`51`** (`127.4`) | **`0.9545`** | **`1.0000`** | **`1.0000`** | `0.2909` | **`0.9773`** | `0.9394` | **`1.0000`** | **`0.0273`** | **`271.20 / 342.63 ms`** | **`295.01 / 371.15 ms`** | **`0`** | `14/14` |
| **`combined_rrf_k15_opt` [Recall Buf]** | **`51`** (`127.4`) | **`0.9545`** | **`1.0000`** | **`1.0000`** | `0.2909` | **`0.9773`** | `0.9394` | **`1.0000`** | **`0.0273`** | `353.61 / 474.66 ms` | `379.79 / 502.56 ms` | **`0`** | `14/14` |

---

## 2. Representative Query Behavior (Actual Ranks, Scores & Outcomes)

- **Improved (`EVAL-ORGB-011` — Hybrid Essential, `EVAL-ORGB-004` — Phase B Chunking Essential, `M10-ORGA-011` — Cross-Page Healing):**
  - `EVAL-ORGB-011` (*"standard return window for monthly and annual plans"*): `orig_dense_ce_k20_base` and `opt_chunks_dense_ce_k15` both scored **`Rec@5 = 0.0000` (`nDCG@5 = 0.0000`)** because dense search misses the exact keyword leaf; **`combined_rrf_k15_opt` recovers it to Rank 5 (`Rec@5 = 1.0000`, `nDCG@5 = 0.4307`)**.
  - `EVAL-ORGB-004` (*"sign-in link expires ... lockout period"*): coalesced small H3 siblings lift `Rec@5` from `0.0000 -> 1.0000` and `nDCG@5` from `0.0000 -> 0.9197` (`chunk 5` at Rank 1, logit `3.7782`).
  - `M10-ORGA-011` (*"personal data access ... disciplinary action"*): healing the Page 1->2 break lifts `Rec@5` from `0.5000 -> 1.0000` and `nDCG@5` from `0.8262 -> 1.0000`.
- **Trade-Offs / Rank Swaps (`EVAL-ORGA-005`, `M10-ORGA-001`, `M10-ORGB-003`):**
  - All retain **`Rec@5 = 1.0000`** within Top 5: `EVAL-ORGA-005` moves from Rank 3 (`0.5000`) to Rank 4 (`0.4307`) because coalesced chunks alter Stage-1 competition; `M10-ORGB-003` swaps grade-1 prose (`1.6789`) ahead of grade-2 table (`1.5713`) at Ranks 1–2 (`nDCG@5 1.0000 -> 0.7967`).
- **Neutral Exact Ties (`15/28` M7 queries & `13/22` M10 queries):** Clear queries such as `EVAL-ORGA-001` (`nDCG@5 = 1.0000`, Rank 1 logit `7.0274`) and `M10-ORGA-002` (`nDCG@5 = 1.0000`, Rank 1 logit `3.6294 -> 4.2199`) stay untouched at Rank 1.

---

## 3. Final Decision & Roadmap Completion

- **Selected End-to-End Pipeline Configuration (`combined_rrf_k10_opt` primary; `k=15` conservative):**
  - **Chunking (Phase B):** M3 Markdown `coalesce_small_h3=True` (`small_h3_min_tokens=80`) + M9 PDF `structure_aware_v2=True`, `level2_window_tokens=256`, `prose_overlap_tokens=50` (0 splits on `<=256`-WP PDFs, 50-WP safety continuity only on `>256`-WP PDFs; tables unsplit & non-overlapping).
  - **Retrieval & Reranking (Phase A):** PostgreSQL FTS (`idx_kb_fts_en`) + pgvector dense fused via deterministic **RRF (`k_rrf=20`, `1:1`)** with SQL `org_id` + `authorized_tiers` prefilters under RLS, **`candidate_k=10`** (`15` conservative), and **`CrossEncoderRerankerClient` FP32 (`length_bucket_batching=True`, `batch_size=8`, 4 CPU threads, `dynamic_quantization=False`)**.
- **Why Better & Net Gains:** Compared against the original M8 / Stage-6C Dense `k=20` baselines, **`combined_rrf_k10_opt`** improves M7 **`Rec@5 +0.0893`** (`0.8512 -> 0.9405`), **`HR@5 0.9286 -> 1.0000`**, **`nDCG@5 +0.0542`**, and **`Pass@5 +0.0773`** while cutting M7 **`total_p50` by `-62.3%`** (`569.7 -> 214.8 ms`); on M10 PDFs it achieves **`Rec@5 = 1.0000`**, **`Pass@5 = 1.0000`**, **`0` weak cases**, **`-50%` duplicate retrieval** (`0.0545 -> 0.0273`), and **`-48.2%` `total_p50`** (`569.8 -> 295.0 ms`) with **`29/29` (`15/15 + 14/14`) security pass**.
- **Remaining Trade-Offs:** M10 `nDCG@5` is slightly lower (`0.9518 -> 0.9394`, `-0.0124`) due to Top-5 swaps between grade-1 prose and grade-2 tables; `M7` has `7` non-adjacent multi-section weak cases remaining; production config flags remain opt-in until explicit promotion approval.
- **Roadmap Status:** All 7 planned experiments (`Exp 1` through `Exp 7`) in the retrieval & chunking optimization roadmap are complete and verified.
