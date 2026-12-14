# Experiment 6: PDF Chunk Overlap Optimization (Level-2 WordPiece Overlap `0, 50, 80, 100`)

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB (`127.0.0.1:5436`):** Experiment 5 baseline `rag_exp5_m10_db` (`52` chunks, `READ ONLY`) vs. isolated Experiment 6 DBs `rag_exp6_w256_ov0_db` (`51`), `rag_exp6_w180_ov0_db` (`55`), `rag_exp6_w180_ov50_db` (`55`), `rag_exp6_w180_ov80_db` (`56`), and `rag_exp6_w180_ov100_db` (`56`) — ports `5434` (M7) & `5435` (M9/M10), Exp 1–5 baselines, frozen datasets, and M3 Markdown pipeline left completely untouched.  
**Fixed Retrieval & Reranking Settings:** Stage-1 RRF (`k_rrf = 20`, `1:1`) and Stage-2 `CrossEncoderRerankerClient` `opt_fp32_bs8` (`candidate_k = 15`, `batch_size = 8`, `length_bucket_batching = True`).  
**Evaluation Runner:** [scripts/run_exp6_pdf_overlap_evaluation.py](../../scripts/run_exp6_pdf_overlap_evaluation.py)  
**Test Suite:** [tests/test_exp6_pdf_overlap.py](../../tests/test_exp6_pdf_overlap.py) (`6/6` passed, including live port-`5436` security isolation test)  
**Summary JSON:** [eval/reports/exp6_pdf_overlap/exp6_pdf_overlap_summary.json](../../eval/reports/exp6_pdf_overlap/exp6_pdf_overlap_summary.json)  
**Representative Samples JSON:** [eval/reports/exp6_pdf_overlap/exp6_representative_samples.json](../../eval/reports/exp6_pdf_overlap/exp6_representative_samples.json)  
**Senior Visual Report:** [docs/reports/RAG_Retrieval_Optimization_Report.html](../reports/RAG_Retrieval_Optimization_Report.html)

---

## 1. Level-1 & Level-2 Design Summary

1. **Level-1 Preservation (Experiment 5 Unchanged Baseline):**
   - `DEFAULT_STRUCTURE_AWARE_V2 = False`, `DEFAULT_PROSE_OVERLAP_TOKENS = 0`, and `DEFAULT_LEVEL2_PROSE_WINDOW_TOKENS = None` keep production and Exp 5 defaults untouched.
   - When Level-2 window delegation is explicitly requested (`level2_window_tokens` set or `prose_overlap_tokens > 0`), `_chunk_prose_segment_v2()` ([src/rag/ingestion/pipeline.py](../../src/rag/ingestion/pipeline.py)) preserves complete Level-1 logical sections (including cross-page continuity, heading breadcrumbs, page-span markers, list blocks, and small-H3 coalescing) without splitting sections prematurely inside Level 1.
2. **Level-2 Sliding WordPiece Overlap (`split_text_to_fit_budget` + `ensure_chunks_within_token_budget`):**
   - Implemented in [src/rag/ingestion/table_normalizer.py](../../src/rag/ingestion/table_normalizer.py) and [src/rag/ingestion/pipeline.py](../../src/rag/ingestion/pipeline.py).
   - **No unnecessary splits:** Any prose section whose full `count_tokens(breadcrumb + body)` already fits `<= active_window` passes through Level 2 untouched.
   - **Boundary-safe overlap:** When a single logical prose section exceeds `active_window`, sliding windows fit sentence/list-item -> word boundaries up to `active_window` and step backward by `<= overlap_tokens` actual WordPiece tokens (measured via `embedding_client.count_tokens()` minus special-token baseline `count_tokens("")`).
   - **Strict Isolation & Hard Limits:** Overlap never crosses unrelated headings, documents, or tables (`| Type: table` enforces `overlap = 0`, complete rows, and repeated `Columns:` headers). Every final chunk obeys `<= 256` WordPiece tokens (`[CLS]` and `[SEP]` included) with zero truncation.

---

## 2. Why Two Windows Were Tested (`w256` vs. `w180`)

Across all `5` M10 PDFs (and all `15` sample PDFs in `data/pdf_samples/`), once Experiment 5 removes duplicate section headers and page-break artifacts, **every single logical prose & table section fits `<= 255` WordPiece tokens** (`Customer Refund Policy > 7.` = `255` WP max):
- Under **`level2_window_tokens = 256`** (`embed_max_tokens = 256`), respecting the no-unnecessary-splitting rule (`<= 256` WP) yields **zero splits (`51` chunks across `0`, `50`, `80`, and `100` WP overlap)** — proving that `w256_ov0` avoids Exp 5's `235`-WP split of Section 7 cleanly.
- To measure real empirical trade-offs across `0`, `50`, `80`, and `100` WordPiece overlap on split PDF sections without arbitrarily fracturing short sections, we also swept **`level2_window_tokens = 180`** (M9's `DEFAULT_PROSE_CEILING_TOKENS = 180`), where **`4` M10 prose sections (`> 180` WP)** split in Level 2 while the other `47` chunks (`<= 180` WP prose & all `12` tables) stay completely unsplit.

---

## 3. Side-by-Side Measured Results (`127.0.0.1:5436`, `M10 = 22` Queries / `14` Security Checks)

### 3.1 Chunk Count, WordPiece Distribution & Storage

| Config | Window / Overlap | Chunks (`Prose/Tbl`) | Min / Mean / p50 / p95 / Max WP | `<60` WP | `>256` WP | Measured Pair Overlaps (WP) | Total WP Tokens | UTF-8 Bytes | PG Relation Bytes |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `exp5_baseline` | `235 / 0` | `52` (`40/12`) | `49 / 126.0 / 117.5 / 201.6 / 222` | `2` | `0` | `[0, 0, 0]` (`0.0`) | `6,553` | `31,213` | `417,792` |
| **`w256_ov0`** | `256 / 0` | **`51`** (`39/12`) | `49 / 127.4 / 118.0 / 202.0 / 255` | `2` | `0` | `[0, 0]` (`0.0`) | **`6,498`** | **`31,006`** | **`352,256`** |
| `w180_ov0` | `180 / 0` | `55` (`43/12`) | **`42`** / `119.7 / 107.0 / 184.9 / 209` | **`5`** | `0` | `[0, 0, 0, 0, 0, 0]` (`0.0`) | `6,582` | `31,301` | `352,256` |
| **`w180_ov50`** | `180 / 50` | `55` (`43/12`) | `49 / 123.3 / 117.0 / 184.9 / 209` | `2` | `0` | `[0, 50, 50, 49, 0, 49]` (`33.0`) | `6,780` | `32,385` | `360,448` |
| `w180_ov80` | `180 / 80` | `56` (`44/12`) | `49 / 125.1 / 124.0 / 184.8 / 209` | `2` | `0` | `[0, 80, 80, 80, 80, 0, 79]` (`57.0`) | `7,004` | `33,508` | `360,448` |
| `w180_ov100` | `180 / 100` | `56` (`44/12`) | `49 / 126.9 / 135.5 / 184.8 / 209` | `2` | `0` | `[0, 100, 100, 100, 100, 0, 99]` (`71.3`) | `7,104` | `34,010` | `360,448` |

*Note: Zero entries inside `Measured Pair Overlaps` correspond to separate prose runs delimited by an intervening table inside the same H2 heading, proving overlap never crosses tables.*

### 3.2 Retrieval Quality, Duplicate Retrieval Rate, Reranking Latency & Security

#### Stage-2 Primary Pipeline (`RRF k=15` + `CrossEncoderRerankerClient` `opt_fp32_bs8`)

| Config | HR@1 | HR@5 | Rec@5 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Dup Rate@5 (Same-Sec / Ov Pairs) | Rerank p50 / p95 | Total p50 | Sec |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `exp5_baseline` | `0.9545` | `1.0000` | `1.0000` | `0.2909` | `0.9773` | **`0.9394`** | `1.0000` | `0.0364` (`4/22q`, `0` ov pairs) | `468.52 / 672.63 ms` | `495.49 ms` | `14/14` |
| **`w256_ov0`** | `0.9545` | `1.0000` | `1.0000` | `0.2909` | `0.9773` | **`0.9394`** | `1.0000` | **`0.0273`** (`3/22q`, `0` ov pairs) | `362.53 / 490.82 ms` | `396.02 ms` | `14/14` |
| `w180_ov0` | `0.9545` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9360` | `1.0000` | `0.0727` (`7/22q`, `0` ov pairs) | `365.90 / 547.38 ms` | `393.76 ms` | `14/14` |
| **`w180_ov50`** | `0.9545` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9385` | `1.0000` | `0.0727` (`7/22q`, `5` ov pairs) | `354.27 / 565.65 ms` | `385.24 ms` | `14/14` |
| `w180_ov80` | `0.9545` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9380` | `1.0000` | `0.1091` (`9/22q`, `7` ov pairs) | `351.62 / 452.11 ms` | `385.07 ms` | `14/14` |
| `w180_ov100` | **`0.9091`** | `1.0000` | `1.0000` | `0.3273` | **`0.9545`** | **`0.9241`** | `1.0000` | `0.1091` (`9/22q`, `7` ov pairs) | `366.70 / 506.67 ms` | `397.79 ms` | `14/14` |

*(Stage-1 RRF `k=20` before reranking also passed `14/14` security on every run; Stage-1 `w180_ov100` dropped `MRR@5 0.9545 -> 0.9318` and `nDCG@5 0.9284 -> 0.9092` while `Dup5` rose `0.0818 -> 0.1182`.)*

---

## 4. Configuration Comparison & Winning Recommendation

- **`w256_ov0` (Production Window `256`, `overlap = 0`) — Recommended Default Window:**
  - Keeps all `<= 256`-WP PDF sections completely intact (`51` chunks, avoiding Exp 5's `235`-WP split of `Customer Refund Policy > Sec 7`), achieving lowest duplicate retrieval (`0.0273`), smallest text/index footprint (`31,006 B` text / `352,256 B` PG relation), `Rec@5 = 1.0000`, `MRR@5 = 0.9773`, `nDCG@5 = 0.9394`, `362.53 ms` rerank p50, and `14/14` security.
- **`w180_ov50` (`50` WordPiece Overlap) — Recommended Overlap Whenever Sections Exceed the Level-2 Window:**
  - **Pros:** Eliminates sub-`49`-WP tail orphans created by `ov=0` (`42 WP -> 49 WP`, `<60 WP: 5 -> 2`), reconnects boundary sentences (`Data Privacy > 3.`, `Refund Eligibility`), recovers Stage-2 `nDCG@5` (`0.9360 -> 0.9385`) without adding extra chunks (`55 == 55`) or inflating Stage-2 `Dup5` (`0.0727 == 0.0727`).
  - **Why `0` loses when forced to split:** Leaves tiny `42–58` WP tail chunks (`5` chunks `<60` WP) disconnected from their preceding list/paragraph rules.
  - **Why `80` and `100` are rejected:** Expand split count (`55 -> 56` by splitting `Section 7` into 3 chunks), increase UTF-8 storage (`+8.1%` / `+9.7%` vs `w256`), raise Stage-2 duplicate retrieval by `+50%` (`0.0727 -> 0.1091`), and at `100` WP cause an artificial middle chunk in `Customer Refund Policy > 7.` (`M10-ORGA-009` logit `6.790 > 6.292`) to demote canonical chunks, dropping `HR@1` (`0.9545 -> 0.9091`), `MRR@5` (`0.9773 -> 0.9545`), and `nDCG@5` (`0.9385 -> 0.9241`).
- **Overall Recommendation:** Pair **Experiment 5 (`structure_aware_v2=True`)** with **`level2_window_tokens = 256` and `prose_overlap_tokens = 50`** for PDFs (retaining opt-in defaults until final milestone decision): sections `<= 256` WP never split unnecessarily (`0` duplication, `51` chunks on M10), while any longer `> 256`-WP PDF section in production receives bounded `50`-WP contextual overlap without degrading precision or Top-5 slots.

---

## 5. Final Configuration Validation (`256/0` vs. `256/50` vs. `180/50`)

Direct head-to-head validation executed via [scripts/run_exp6_final_validation.py](../../scripts/run_exp6_final_validation.py) into [eval/reports/exp6_final_validation/](../../eval/reports/exp6_final_validation/) against `rag_exp6_w256_ov0_db` (baseline), `rag_exp6_w256_ov50_db` (new validation DB), and `rag_exp6_w180_ov50_db` (comparison) on port `5436` (`M10 = 22` queries, `14` security checks, `RRF k=20 1:1`, `opt_fp32_bs8` at `candidate_k=15`):

| Pipeline | Config (`win / ov`) | Chunks (`Min/Mean/Max WP`) | `>256` WP | Text / PG Table Bytes | HR@1 | HR@5 | Rec@5 | Prec@5 | MRR@5 | nDCG@5 | Pass@5 | Dup Rate@5 | Rerank p50 / p95 | Total p50 | Sec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Stage-2 (`k=15`) | `256 / 0` | `51` (`49 / 127.4 / 255`) | `0` | `31,006 / 196,608` | `0.9545` | `1.0000` | `1.0000` | `0.2909` | `0.9773` | `0.9394` | `1.0000` | `0.0273` (`3/22q, 0 ov`) | `390.43 / 521.93 ms` | `417.12 ms` | `14/14` |
| **Stage-2 (`k=15`)** | **`256 / 50`** | **`51` (`49 / 127.4 / 255`)** | `0` | **`31,006 / 196,608`** | **`0.9545`** | **`1.0000`** | **`1.0000`** | `0.2909` | **`0.9773`** | **`0.9394`** | **`1.0000`** | **`0.0273` (`3/22q, 0 ov`)** | `365.18 / 499.88 ms` | `389.81 ms` | `14/14` |
| Stage-2 (`k=15`) | `180 / 50` | `55` (`49 / 123.3 / 209`) | `0` | `32,385 / 204,800` | `0.9545` | `1.0000` | `1.0000` | `0.3273` | `0.9773` | `0.9385` | `1.0000` | `0.0727` (`7/22q, 5 ov`) | `337.91 / 413.76 ms` | `363.50 ms` | `14/14` |
| Stage-1 (`k=20`) | `256 / 0` & `256 / 50` | `51` | `0` | `31,006` | `0.8636` | `1.0000` | `0.9773` | `0.2818` | `0.9318` | `0.9080` | `1.0000` | `0.0273` (`3/22q, 0 ov`) | `—` | `26.05 / 29.18 ms` | `14/14` |
| Stage-1 (`k=20`) | `180 / 50` | `55` | `0` | `32,385` | `0.9091` | `1.0000` | `1.0000` | `0.3273` | `0.9545` | `0.9191` | `1.0000` | `0.0909` (`9/22q, 7 ov`) | `—` | `26.61 ms` | `14/14` |

- **Empirical Answer:** On M10 PDFs (`max = 255 <= 256` WP), **`256/50` is empirically identical to `256/0`** (`0` extra chunks, `0` extra text bytes, `0` extra duplicate retrieval, identical IR scores). Forcing `180/50` adds `+4` chunks, `+4.4%` text storage, and `2.66×` Stage-2 duplicate retrieval (`0.0273 -> 0.0727`) while `nDCG@5` dips slightly (`0.9394 -> 0.9385`). Thus **`256/0`** is the proven M10 winner on observed metrics alone, and **`256/50`** is a zero-overhead defensive configuration that behaves identically on `<=256`-WP PDFs while protecting boundary continuity only if future PDF sections exceed `256` WP.

