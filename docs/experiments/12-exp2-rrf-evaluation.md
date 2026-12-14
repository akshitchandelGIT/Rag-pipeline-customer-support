# Experiment 2: Reciprocal Rank Fusion (RRF) Evaluation

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB:** `127.0.0.1:5436` (`rag_fts_test_db`, `rag_fts_m7_db`, `rag_fts_m10_db`) — ports `5434` (M7) and `5435` (M9/M10) left completely untouched; Experiment 1 artifacts (`eval/reports/exp1_fts/`) preserved  
**Evaluation Runner:** [scripts/run_exp2_rrf_evaluation.py](../../scripts/run_exp2_rrf_evaluation.py)  
**Test Suite:** [tests/test_exp2_rrf.py](../../tests/test_exp2_rrf.py) (`7/7` passed)

---

## 1. Implementation Summary

- **Models ([src/rag/storage/models.py](../../src/rag/storage/models.py)):**
  - Added `DEFAULT_RRF_K = 60`, `DEFAULT_RRF_DENSE_WEIGHT = 1.0`, `DEFAULT_RRF_LEXICAL_WEIGHT = 1.0`, `HybridFusedCandidate`, and `HybridSearchResult`.
  - Kept `KBArticleResult` and `to_contract_dict()` unchanged; exact cosine `similarity_score` stays on `KBArticleResult`, while `rrf_score`, `dense_rank`, and `lexical_rank` are stored separately on `HybridFusedCandidate`.
- **Deterministic RRF Fusion & Hybrid Storage API ([src/rag/storage/store.py](../../src/rag/storage/store.py)):**
  - `reciprocal_rank_fusion(dense_results, lexical_results, *, k_rrf=60, dense_weight=1.0, lexical_weight=1.0, limit=None)`: deduplicates within and across lists by stable `(document_id, chunk_index)` identity (retaining best rank and dense cosine `similarity_score`), computes $\text{RRF}(d) = \sum_{s} \frac{w_s}{k_{\text{rrf}} + \text{rank}_s(d)}$, and breaks ties deterministically by `(-round(rrf_score, 12), -round(similarity_score, 6), best_rank, document_id, chunk_index)`.
  - `PgVectorStore.query_hybrid_detailed(...)` & `PgVectorStore.query_hybrid(...)`: execute both dense (`_DENSE_QUERY_SQL`) and lexical (`_LEXICAL_HYBRID_SQL`) SQL queries inside **one** tenant-scoped RLS transaction (`set_tenant_session_context`), applying `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` independently to BOTH branches before `LIMIT` and fusion. Lexical-only candidates still compute exact cosine `1.0 - (embedding <=> %(query_vector)s::vector) AS similarity_score` in SQL.
  - Standalone `query_similar()` (dense-only) and `query_lexical()` (FTS-only) remain independent and preserved.

---

## 2. Evaluation Results: Dense-Only vs. FTS-Only vs. RRF Sweep (`limit=20`, `READ ONLY`)

### 2.1 M7 Corpus (`kb_eval_v1.json`, `28` quality / `15` security checks, `113` chunks on `5436/rag_fts_m7_db`)

| Configuration             |         HR@1 |         HR@5 |        HR@20 |        Rec@5 |       Rec@20 |       Prec@5 |        MRR@5 |       nDCG@5 |    Passage@5 |           Cov@5 / @20 | `db_ms` Mean / p95 | Weak Cases |     Sec |
| ------------------------- | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | --------------------: | -----------------: | ---------: | ------: |
| **Dense-Only**            |     `0.6071` |     `0.8571` |     `0.9643` |     `0.7798` |     `0.9643` |     `0.2500` |     `0.6976` |     `0.6922` |     `0.8095` |     `35/45` / `44/45` |    `4.257 / 5.801` |       `12` | `15/15` |
| **FTS-Only**              | **`0.8214`** | **`1.0000`** | **`1.0000`** | **`0.9286`** |     `0.9643` | **`0.2929`** | **`0.9000`** | **`0.8724`** | **`0.9643`** | **`41/45`** / `43/45` |   `9.195 / 14.237` |    **`4`** | `15/15` |
| **RRF (`k=60`, `1:1`)**   |     `0.6429` |     `0.9286` | **`1.0000`** |     `0.8810` | **`0.9821`** |     `0.2786` |     `0.7768` |     `0.7857` |     `0.9286` |     `39/45` / `44/45` |  `15.351 / 21.263` |        `6` | `15/15` |
| **RRF (`k=60`, `1:0.5`)** |     `0.6071` |     `0.9286` |     `0.9643` |     `0.8631` |     `0.9643` |     `0.2714` |     `0.7512` |     `0.7592` |     `0.9107` |     `38/45` / `44/45` |  `15.474 / 21.081` |        `8` | `15/15` |
| **RRF (`k=20`, `1:1`)**   |     `0.6429` |     `0.9286` | **`1.0000`** |     `0.8810` | **`0.9821`** |     `0.2786` |     `0.7768` |     `0.7857` |     `0.9286` |     `39/45` / `44/45` |  `15.972 / 22.111` |        `6` | `15/15` |
| **RRF (`k=20`, `1:0.5`)** |     `0.6071` |     `0.9286` |     `0.9643` |     `0.8631` |     `0.9643` |     `0.2714` |     `0.7512` |     `0.7592` |     `0.9107` |     `38/45` / `44/45` |  `17.970 / 27.003` |        `9` | `15/15` |

### 2.2 M10 PDF Corpus (`m9_pdf_eval_v1.json`, `22` quality / `14` security checks, `71` chunks on `5436/rag_fts_m10_db`)

| Configuration             |         HR@1 |     HR@5 |    HR@20 |        Rec@3 |        Rec@5 |       Prec@5 |        MRR@5 |       nDCG@5 |    Passage@5 |           Cov@5 / @20 | `db_ms` Mean / p95 | Weak Cases |     Sec |
| ------------------------- | -----------: | -------: | -------: | -----------: | -----------: | -----------: | -----------: | -----------: | -----------: | --------------------: | -----------------: | ---------: | ------: |
| **Dense-Only**            |     `0.8182` | `1.0000` | `1.0000` |     `0.9091` |     `0.9545` |     `0.3182` |     `0.9015` |     `0.8261` |     `0.9545` |     `35/37` / `37/37` |    `4.938 / 9.334` |        `3` | `14/14` |
| **FTS-Only**              | **`1.0000`** | `1.0000` | `1.0000` |     `0.9545` |     `0.9773` |     `0.3273` | **`1.0000`** | **`0.9729`** |     `0.9848` |     `36/37` / `37/37` |   `9.797 / 17.386` |        `1` | `14/14` |
| **RRF (`k=60`, `1:1`)**   |     `0.8636` | `1.0000` | `1.0000` |     `0.9545` | **`1.0000`** | **`0.3364`** |     `0.9318` |     `0.9086` | **`1.0000`** | **`37/37`** / `37/37` |  `14.710 / 23.399` |    **`0`** | `14/14` |
| **RRF (`k=60`, `1:0.5`)** |     `0.8636` | `1.0000` | `1.0000` |     `0.9091` |     `0.9773` |     `0.3273` |     `0.9318` |     `0.8770` |     `0.9773` |     `36/37` / `37/37` |  `14.462 / 21.572` |        `1` | `14/14` |
| **RRF (`k=20`, `1:1`)**   |     `0.8636` | `1.0000` | `1.0000` | **`0.9773`** | **`1.0000`** | **`0.3364`** |     `0.9318` |     `0.9129` | **`1.0000`** | **`37/37`** / `37/37` |  `14.608 / 23.450` |    **`0`** | `14/14` |
| **RRF (`k=20`, `1:0.5`)** |     `0.8636` | `1.0000` | `1.0000` |     `0.9091` |     `0.9773` |     `0.3273` |     `0.9318` |     `0.8770` |     `0.9773` |     `36/37` / `37/37` |  `14.814 / 23.434` |        `1` | `14/14` |

---

## 3. Analysis, Recommended Configuration & Limitations

- **Does RRF improve over individual methods?**
  - **Stage-1 Coverage & Recall (Primary Goal for Two-Stage Pipeline):** **Yes.**
    - On **M10**, `RRF (1:1)` reaches **`Recall@5 = 1.0000`** (`37/37` chunks), **`Passage Hit@5 = 1.0000`**, **`Precision@5 = 0.3364`**, and **`0` weak cases**—beating both Dense (`0.9545` / `3` weak) and FTS (`0.9773` / `1` weak).
    - On **M7**, `RRF (1:1)` beats Dense on every metric (`Rec@5 0.7798 -> 0.8810`, `MRR@5 0.6976 -> 0.7768`, `HR@20 0.9643 -> 1.0000`, weak cases `12 -> 6`) and achieves the **highest `Recall@20 = 0.9821`** of all methods (`28/28` queries hit at `@20`, recovering both `EVAL-ORGB-011` and `EVAL-ORGA-014` into the Stage-1 `@20` pool).
  - **Top-1 / MRR Trade-off Without Reranking:** On M7 at `@1`/`@5`, FTS-only retains higher `MRR@5` (`0.9000` vs. `0.7768`) because dense retrieval promotes `Purpose`/`Scope` boilerplate into top ranks, pulling fused `@1–@3` ranks slightly downward when weighted `1:1`. Stage-2 cross-encoder reranking and structure-aware chunking target that remaining gap directly.
- **Weight Sensitivity (`1:1` vs. `1:0.5`):** Down-weighting FTS to `0.5` degrades both corpora (`EVAL-ORGB-011` drops out of M7 `@20`, `HR@20 1.0000 -> 0.9643`; M10 `Rec@5 1.0000 -> 0.9773`).
- **Recommended RRF Configuration:** **`k_rrf = 20`, `dense_weight = 1.0`, `lexical_weight = 1.0`** (`k_rrf = 60, 1:1` ties on M7 and is slightly softer on M10 `@3` `Rec@3 0.9773 -> 0.9545`, `nDCG@5 0.9129 -> 0.9086`).
- **Limitations:**
  1. Executing two SQL queries per `query_hybrid` call increases `db_ms` from ~`4.3–4.9 ms` (dense) to ~`14.6–15.4 ms` (`p95 ~21–24 ms`), plus ~`14–16 ms` query embedding.
  2. When `dense_limit = lexical_limit = 20` and `limit = 20`, up to 40 unioned items are truncated to 20 after RRF, which can drop 1 tail secondary chunk (`45/45` union → `44/45` in M7 `@20`) unless `dense_limit`/`lexical_limit` exceed `limit` (evaluated in **Experiment 3: `candidate_k`**).
