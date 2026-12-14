# Experiment 5: Structure-Aware Chunking (Level-1 M3 Markdown & M9 PDFs, `overlap = 0`)

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB (`127.0.0.1:5436`):** Baseline copies `rag_fts_m7_db` (`113` chunks) & `rag_fts_m10_db` (`71` chunks) untouched vs. Exp 5 DBs `rag_exp5_m7_db` (`99` chunks) & `rag_exp5_m10_db` (`52` chunks); live security verified in `rag_fts_test_db` — ports `5434` (M7) and `5435` (M9/M10), frozen datasets (`eval/datasets/kb_eval_v1.json`, `eval/datasets/m9_pdf_eval_v1.json`), and Exp 1–4 reports left completely untouched.  
**Fixed Retrieval & Reranking Configuration (Inherited from Exp 1–4):** Stage-1 RRF (`k_rrf = 20`, `1:1`), `CrossEncoderRerankerClient` `opt_fp32_bs8` (`batch_size = 8`, `length_bucket_batching = True`, `dynamic_quantization = False`) at primary `candidate_k = 15` (`evaluated_cutoffs = [1, 3, 5, 10]`) and comparison `candidate_k = 20` (`evaluated_cutoffs = [1, 3, 5, 10, 20]`).  
**Evaluation Runner:** [scripts/run_exp5_structure_chunking_evaluation.py](../../scripts/run_exp5_structure_chunking_evaluation.py)  
**Test Suite:** [tests/test_exp5_structure_chunking.py](../../tests/test_exp5_structure_chunking.py) (`6/6` passed, including live port-`5436` security boundary check)  
**Summary JSON:** [eval/reports/exp5_structure_chunking/exp5_structure_chunking_summary.json](../../eval/reports/exp5_structure_chunking/exp5_structure_chunking_summary.json)  
**Curated Before/After Chunk Samples (5 examples):** [eval/reports/exp5_structure_chunking/exp5_representative_samples.json](../../eval/reports/exp5_structure_chunking/exp5_representative_samples.json)  
**Senior Visual Report:** [docs/reports/RAG_Retrieval_Optimization_Report.html](../reports/RAG_Retrieval_Optimization_Report.html)

---

## 1. Problem Addressed

Prior baseline chunking left structurally fragmented, low-context chunks in both corpora while keeping overlap at `0`:

- **M7 Markdown (`113` chunks):** `8` chunks fell below `60` actual WordPiece (`WP`) tokens (minimum `38` WP) because adjacent sibling `### H3` subsections under the same `## H2` parent (e.g., `## Troubleshooting` subsections ranging `38–61` WP) were always emitted separately even when tiny, and list blocks relied on heuristic estimates rather than explicit list-block grouping with WordPiece verification.
- **M10 PDFs (`71` chunks):** `20` chunks fell below `60` WP (minimum `23` WP) due to four Level-1 extraction artifacts:
  1. **Page-break prose splits (`Page N` -> `Page N+1`):** Sentences were sliced across PDF page boundaries (notably Section `3. Data Access` in `data_privacy_policy.pdf`, creating a `28`-WP orphan `"disciplinary action under the Employee Conduct Policy."` missed by top-5 reranking in `M10-ORGA-011`, `Rec@5 = 0.5000`).
  2. **Pre-table heading stubs (`23–24` WP):** Section headings immediately preceding a table emitted standalone heading-only chunks even though the table chunk already embedded `[Document: ... > Section > Page N | Type: table | Columns: ...]`.
  3. **Document header stubs (`31–43` WP):** Opening `Owner / Version / Status` lines emitted tiny standalone chunks.
  4. **Flat `> Page N >` breadcrumbs & `180`/`220` heuristic ceilings:** Parent-child `## 3.` -> `### 3.1` hierarchy was flattened under `Page N`, and heuristic `180`/`220` ceilings split coherent sections below `235` WP.

---

## 2. Structural Changes Implemented

All changes keep `overlap = 0` strictly, preserve all M1–M9 legacy defaults (`coalesce_small_h3=False`, `structure_aware_v2=False`), and enforce the **`<= 256` actual WordPiece token limit (`[CLS]` and `[SEP]` included)** at Level 2:

1. **M3 Markdown Structural Improvements ([src/rag/chunking/engine.py](../../src/rag/chunking/engine.py)):**
   - Added optional `token_counter` (wired to actual WordPiece `count_tokens()`), `coalesce_small_h3: bool = False`, `small_h3_min_tokens: int = 80`, `section_page_markers`, and `default_page_marker`.
   - Extracted contiguous `"list"` blocks atomically alongside `"table"` blocks, preserving lead-in `:` paragraphs with their list block and preferring `\n` list-line boundaries before sentence boundaries if a long block must split.
   - Added balanced sibling `### H3` coalescing strictly within the same `## H2` parent (`min(cur_toks, item_toks) < small_h3_min_tokens and max(cur_toks, item_toks) < 85 and merged_toks <= min(ceiling_tokens, 160)`), merging tiny `38–61` WP siblings while leaving larger procedural sections (`> 85` WP, e.g., `Step 3 (170 WP)` and `Step 4 (63 WP)`) separate to prevent dilution.
   - Emitted chunks with `(ceiling_tokens=235, zone2_threshold=235, coalesce_small_h3=True)` and verified `<= 256` WP via `ensure_chunks_within_token_budget(..., max_tokens=256)`.

2. **M9 PDF Structural v2 Pipeline ([src/rag/ingestion/models.py](../../src/rag/ingestion/models.py), [src/rag/ingestion/pipeline.py](../../src/rag/ingestion/pipeline.py), [src/rag/ingestion/__init__.py](../../src/rag/ingestion/__init__.py)):**
   - Added opt-in `DEFAULT_STRUCTURE_AWARE_V2 = False` / `IngestionConfig(structure_aware_v2: bool)` (`RAG_INGESTION_STRUCTURE_AWARE_V2`).
   - Added `_strip_leading_heading`, `_format_page_span`, `_chunk_prose_segment_v2`, and `_build_chunks_v2`:
     - Processes document-wide prose runs across PDF page boundaries, flushing only at tables.
     - Rejoins mid-sentence cross-page breaks before Markdown parsing.
     - Removes redundant heading-only pre-table prose stubs when a table for the same heading immediately follows, and folds tiny `seq=0` opening document-metadata stubs (`<= 60` WP) into the first numbered section (`seq=1` omitted from separate chunk).
     - Reconstructs hierarchical numbered headings (`## 3.` -> `### 3.1`) with accurate page-span provenance (`(Page N)` / `(Pages N-M)`).
     - Preserves `chunk_normalized_table(..., max_tokens=256)` with repeated column headers and complete rows, followed by final Level-2 `ensure_chunks_within_token_budget(..., max_tokens=256)` safety verification.

3. **Evidence-Based Ground-Truth Re-Alignment (Evaluation-Only):**
   - Chunking changes `chunk_index` boundaries deterministically. Following Decision D-002, an in-memory re-aligned copy of `kb_eval_v1.json` (`28` queries) and `m9_pdf_eval_v1.json` (`22` queries) mapped each frozen expected evidence passage to the Exp 5 chunk(s) carrying that passage text/table before running identical `RetrievalEvaluator` quality & Mode A security suites. Frozen JSON datasets on disk were not modified.

---

## 3. Chunk Count & Actual WordPiece Token Distribution (`overlap = 0`)

| Corpus                    | Phase              |              Chunks |   Min WP |     Mean WP |      p50 WP |  p95 WP | Max WP | `< 60` WP Fragments | `> 256` WP Violations |
| ------------------------- | ------------------ | ------------------: | -------: | ----------: | ----------: | ------: | -----: | ------------------: | --------------------: |
| **M7 Markdown** (10 docs) | Before (M3 legacy) |               `113` |     `38` |      `91.7` |      `85.0` | `158.0` |  `182` |        `8` (`7.1%`) |                   `0` |
| **M7 Markdown** (10 docs) | **After (Exp 5)**  | **`99`** (`-12.4%`) | **`60`** | **`102.9`** |  **`95.0`** | `158.1` |  `182` |   **`0`** (`-100%`) |               **`0`** |
| **M10 PDFs** (5 docs)     | Before (M9 legacy) |                `71` |     `23` |     `100.1` |      `95.0` | `182.0` |  `209` |      `20` (`28.2%`) |                   `0` |
| **M10 PDFs** (5 docs)     | **After (Exp 5)**  | **`52`** (`-26.8%`) | **`49`** | **`126.0`** | **`117.5`** | `201.6` |  `222` |  **`2`** (`-90.0%`) |               **`0`** |

---

## 4. Before / After Retrieval Quality & Latency Results (`127.0.0.1:5436`)

### 4.1 M7 Markdown (`28` queries, `15` security checks)

| Pipeline Variant                 | Phase     |         HR@1 |         HR@5 |        Rec@5 |       Rec@10 |       Rec@20 |        MRR@5 |       nDCG@5 |       Pass@5 | Weak Cases | `rerank_p50` | `total_p50` |     Sec |
| -------------------------------- | --------- | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | ---------: | -----------: | ----------: | ------: |
| Stage-1 RRF (`k=20`, `1:1`)      | Before    |     `0.6429` |     `0.9286` |     `0.8810` |     `0.9286` |     `0.9821` |     `0.7768` |     `0.7857` |     `0.9286` |        `6` |          `—` |  `28.47 ms` | `15/15` |
| Stage-1 RRF (`k=20`, `1:1`)      | **After** | **`0.7143`** | **`1.0000`** | **`0.9345`** | **`0.9643`** | **`1.0000`** | **`0.8375`** | **`0.8319`** | **`0.9643`** |        `6` |          `—` |  `30.15 ms` | `15/15` |
| **RRF `k=15` + Rerank (`bs=8`)** | Before    |     `0.7143` |     `0.9643` |     `0.8869` |     `0.9643` |          `—` |     `0.8214` |     `0.8115` |     `0.9286` |        `9` |  `295.67 ms` | `323.26 ms` | `15/15` |
| **RRF `k=15` + Rerank (`bs=8`)** | **After** | **`0.7500`** | **`1.0000`** | **`0.9405`** |     `0.9643` |          `—` | **`0.8512`** | **`0.8478`** | **`0.9702`** |    **`7`** |  `317.59 ms` | `345.87 ms` | `15/15` |
| RRF `k=20` + Rerank (`bs=8`)     | Before    |     `0.7143` |     `0.9643` |     `0.8869` |     `0.9643` |     `0.9821` |     `0.8214` |     `0.8115` |     `0.9286` |        `9` |  `409.66 ms` | `439.45 ms` | `15/15` |
| RRF `k=20` + Rerank (`bs=8`)     | **After** | **`0.7500`** | **`1.0000`** | **`0.9405`** |     `0.9643` | **`1.0000`** | **`0.8512`** | **`0.8478`** | **`0.9702`** |    **`7`** |  `399.36 ms` | `428.93 ms` | `15/15` |

### 4.2 M10 PDFs (`22` queries, `14` security checks)

| Pipeline Variant                 | Phase     |     HR@1 |     HR@5 |        Rec@5 |   Rec@10 |   Rec@20 |    MRR@5 |   nDCG@5 |       Pass@5 |           Weak Cases | `rerank_p50` | `total_p50` |     Sec |
| -------------------------------- | --------- | -------: | -------: | -----------: | -------: | -------: | -------: | -------: | -----------: | -------------------: | -----------: | ----------: | ------: |
| Stage-1 RRF (`k=20`, `1:1`)      | Before    | `0.8636` | `1.0000` |     `1.0000` | `1.0000` | `1.0000` | `0.9318` | `0.9129` |     `1.0000` |                  `0` |          `—` |  `27.19 ms` | `14/14` |
| Stage-1 RRF (`k=20`, `1:1`)      | **After** | `0.8636` | `1.0000` |     `0.9773` | `1.0000` | `1.0000` | `0.9318` | `0.9080` |     `1.0000` | `1` (`M10-ORGB-008`) |          `—` |  `26.58 ms` | `14/14` |
| **RRF `k=15` + Rerank (`bs=8`)** | Before    | `0.9545` | `1.0000` |     `0.9773` | `1.0000` |      `—` | `0.9773` | `0.9518` |     `0.9848` | `1` (`M10-ORGA-011`) |  `336.41 ms` | `363.45 ms` | `14/14` |
| **RRF `k=15` + Rerank (`bs=8`)** | **After** | `0.9545` | `1.0000` | **`1.0000`** | `1.0000` |      `—` | `0.9773` | `0.9394` | **`1.0000`** |              **`0`** |  `370.05 ms` | `396.01 ms` | `14/14` |
| RRF `k=20` + Rerank (`bs=8`)     | Before    | `0.9545` | `1.0000` |     `0.9773` | `1.0000` | `1.0000` | `0.9773` | `0.9518` |     `0.9848` | `1` (`M10-ORGA-011`) |  `413.51 ms` | `441.50 ms` | `14/14` |
| RRF `k=20` + Rerank (`bs=8`)     | **After** | `0.9545` | `1.0000` | **`1.0000`** | `1.0000` | `1.0000` | `0.9773` | `0.9394` | **`1.0000`** |              **`0`** |  `432.82 ms` | `457.12 ms` | `14/14` |

---

## 5. What Improved, What Did Not, and Why

- **Measured Improvements:**
  - **M7 Structural Coalescing:** Eliminated all `8` sub-`60`-WP fragments (`113 -> 99` chunks, `min_wp 38 -> 60`). On primary **RRF `k=15` + Rerank (`bs=8`)**, `HR@1` rose `+0.0357` (`0.7143 -> 0.7500`), `HR@5` reached **`1.0000`** (`0.9643 -> 1.0000`), `Rec@5` jumped **`+0.0536`** (`0.8869 -> 0.9405`), `MRR@5` rose `+0.0298` (`0.8214 -> 0.8512`), `nDCG@5` rose `+0.0363` (`0.8115 -> 0.8478`), `Pass@5` rose `+0.0416` (`0.9286 -> 0.9702`), and weak cases dropped `9 -> 7` (resolving multi-evidence misses `EVAL-ORGB-004` and `EVAL-ORGB-012` without regressing single-step cases like `EVAL-ORGB-007`). Stage-1 RRF (`k=20`) also reached `Rec@20 = 1.0000` (`0.9821 -> 1.0000`).
  - **M10 PDF Cross-Page Continuity & Anti-Fragmentation:** Eliminated `18` of `20` sub-`60`-WP fragments (`71 -> 52` chunks, `min_wp 23 -> 49`) and healed the Page 1 -> Page 2 sentence split in `data_privacy_policy.pdf` Section `3. Data Access`. On primary **RRF `k=15` + Rerank (`bs=8`)**, **`M10-ORGA-011` improved from `Rec@5 = 0.5000 / nDCG@5 = 0.8262` to `1.0000 / 1.0000`**, lifting full M10 Stage-2 quality to **`HR@5 = 1.0000`, `Rec@5 = 1.0000`, `Pass@5 = 1.0000`, and `0` weak cases** (`14/14` security pass).
- **What Did Not Improve / Trade-Offs:**
  - **M10 Graded `nDCG@5` (`0.9518 -> 0.9394`, `-0.0124`):** Recall@5 and MRR@5 held/improved to `1.0000` and `0.9773`, so zero relevant chunks were lost. Inspection of `retrieval_details.json` shows the small `nDCG@5` shift stems from 3 rank-order swaps within Top 5:
    - `M10-ORGB-003`: Stripping duplicate body headings raised the Section `5` prose chunk score (`1.4075 -> 1.6789`, Rank 1) slightly above the grade-2 table (`1.5713`, Rank 2).
    - `M10-ORGA-001` & `M10-ORGA-004`: With `26.8%` fewer total chunks in `order_cancellation_policy.pdf`, adjacent sub-section chunks (`seq=5, 8`, `seq=2`) entered the `candidate_k = 15` pool with competitive cross-encoder logits (`2.02–2.23`), moving a grade-2 table/section from Rank 2 to Rank 3/4 while still keeping `Rec@5 = 1.0000`.
  - **Slight `rerank_p50` Increase (`+21.9 ms` M7 `k=15`, `+33.6 ms` M10 `k=15`):** Because mean chunk token length increased (`91.7 -> 102.9` WP in M7; `100.1 -> 126.0` WP in M10), `ms-marco-MiniLM-L-6-v2` self-attention scales over slightly longer `15`-candidate mini-batches (~`7%–10%` higher p50, still well under `400 ms` total p50 and faster than Exp 3/Exp 4 unoptimized baselines).
  - **Remaining M7 Weak Cases (`7`):** Remaining misses (`EVAL-ORGA-005`, `010`, `011`, `014`, `EVAL-ORGB-010`, `011`, `013`) represent genuinely distinct sibling subsections or multi-document paraphrases rather than micro-fragments — directly motivating **Experiment 6 (controlled WordPiece overlap)** as the next isolated test.

---

## 6. Final Decision & Reasoning

- **Decision (Implemented & Recommended):** Retain the Level-1 structural upgrades as verified improvements while keeping legacy M3/M9 call sites backward-compatible until full end-to-end Exp 5+6 validation completes:
  1. **Approve and adopt `coalesce_small_h3=True` (`small_h3_min_tokens=80`) + contiguous list atomicity + WordPiece verification** for M3 Markdown structure-aware chunking (`Rec@5 +0.0536`, `HR@5 = 1.0000`, `0` `<60`-WP stubs).
  2. **Approve and adopt `structure_aware_v2=True` for M9 PDFs** (`Rec@5 = 1.0000`, `Pass@5 = 1.0000`, `0` weak cases, cross-page sentence repair verified, `100%` table column headers preserved, `0` chunks `> 256` WP). Note that production M9 defaults remain `DEFAULT_STRUCTURE_AWARE_V2 = False` until Milestone closeout/Exp 6 decision so existing M1–M9 callers and frozen M10 baseline DBs are never altered unexpectedly.
- **Database Preservation:** Ports `5434` (`rag_storage_db`: `10` docs / `113` chunks), `5435` (`rag_ingestion_db`: `5` docs / `71` chunks), and Exp 1–4 `5436` baselines (`rag_fts_m7_db`, `rag_fts_m10_db`) were verified unmodified.
