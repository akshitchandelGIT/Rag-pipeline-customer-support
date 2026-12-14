# Experiment 1: PostgreSQL Full-Text Search (FTS) vs. Dense Retrieval

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB:** `127.0.0.1:5436` (`rag_fts_test_db`, `rag_fts_m7_db`, `rag_fts_m10_db`) — ports `5434` (M7) and `5435` (M9/M10) left completely untouched  
**Evaluation Runner:** [scripts/run_exp1_fts_evaluation.py](../../scripts/run_exp1_fts_evaluation.py)  
**Test Suite:** [tests/test_exp1_fts.py](../../tests/test_exp1_fts.py) (`23/23` passed)

---

## 1. Objective & Scope

Evaluate a PostgreSQL-native lexical retrieval path (`PgVectorStore.query_lexical`) using built-in `tsvector`, `websearch_to_tsquery`, and a zero-column GIN expression index alongside the existing `pgvector` dense retrieval path (`PgVectorStore.query_similar`), strictly isolated to port `5436` and **without** RRF fusion (deferred to Experiment 2).

---

## 2. Implementation Summary

- **GIN Expression Index (Zero Schema Column Changes):**
  - Defined in [docker/init-fts-test-db.sql](../../docker/init-fts-test-db.sql) and `CREATE_FTS_INDEX_SQL` / `ensure_fts_index()` in [src/rag/storage/connection.py](../../src/rag/storage/connection.py):
    ```sql
    CREATE INDEX IF NOT EXISTS idx_kb_fts_en ON knowledge_base_articles
        USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || content));
    ```
  - Preserves exact 9-column parity with [CONTRACTS.md](../CONTRACTS.md) §5 (`knowledge_base_articles`) and backend migration `a60f22bfa6a3`.
- **Lexical Retrieval Method ([src/rag/storage/store.py](../../src/rag/storage/store.py)):**
  - `PgVectorStore.query_lexical(query_text, org_id, authorized_tiers, limit=5) -> List[KBArticleResult]`
  - Shares `_validate_retrieval_scope()` with `query_similar()` (strict RFC 4122 UUID v4 `org_id`, non-empty `VALID_ACCESS_LEVELS`, positive non-bool `limit`) and validates `query_text` via `_prepare_lexical_queries()` (rejecting empty, whitespace-only, non-string, or `> 4096`-char queries fail-closed before any DB call).
  - Applies `WHERE org_id = %(org_id)s AND access_level = ANY(%(authorized_tiers)s)` inside PostgreSQL under transaction-local `set_tenant_session_context(conn, org_id)` (enforcing `app_user` RLS) **before** `ts_rank` scoring and `LIMIT`.
  - **Query Formulation Finding:** Raw `websearch_to_tsquery('english', query)` joins all content words with `&` (`AND`), which returned non-empty results on only `2/28` M7 queries and `4/22` M10 queries for conversational B2B questions. `_prepare_lexical_queries()` therefore preserves explicit websearch syntax (`"phrase"`, `-exclude`, `OR`) when present, and otherwise constructs a safe OR-disjunctive `match_query` (`token1 OR token2 ...`, lowercased so prose `"AND"`/`"NOT"`/`"OR"` are never treated as operators) paired with a `2.0x` `strict_query` conjunction bonus in `ts_rank`.
  - Preserves `query_similar()` and `KBArticleResult` / `to_contract_dict()` unchanged.

---

## 3. Isolated Evaluation Results (Port `5436`, `READ ONLY`)

### 3.1 M7 Corpus (`kb_eval_v1.json`, `28` quality / `15` security checks, `113` chunks in `rag_fts_m7_db`)

| Metric | Dense-Only (`5436`) | FTS-Only (`5436`) | Delta (FTS − Dense) |
|---|---:|---:|---:|
| **Chunk Hit Rate@1** | `0.6071` | **`0.8214`** | `+0.2143` |
| **Chunk Hit Rate@5** | `0.8571` | **`1.0000`** | `+0.1429` |
| **Chunk Hit Rate@20** | `0.9643` | **`1.0000`** | `+0.0357` |
| **Chunk Recall@5** | `0.7798` | **`0.9286`** | `+0.1488` |
| **Chunk Recall@20** | `0.9643` | `0.9643` | `+0.0000` |
| **Chunk MRR@5** | `0.6976` | **`0.9000`** | `+0.2024` |
| **Chunk nDCG@5** | `0.6922` | **`0.8724`** | `+0.1802` |
| **Chunk nDCG@20** | `0.7557` | **`0.8875`** | `+0.1318` |
| **Mean Passage Hit@5** | `0.8095` | **`0.9643`** | `+0.1548` |
| **Candidate Coverage@5 (chunks)** | `35 / 45` (`0.7778`) | **`41 / 45` (`0.9111`)** | `+6` chunks |
| **Candidate Coverage@20 (chunks)** | `44 / 45` (`0.9778`) | `43 / 45` (`0.9556`) | `-1` chunk (`45/45` union) |
| **`db_ms` Mean / p50 / p95 (`limit=20`)** | `4.149 / 4.098 / 5.163` | `10.035 / 9.895 / 17.805` | `+5.886 ms` mean (`0` `embed_ms`) |
| **Mode A Security Gate** | `15 / 15` | `15 / 15` | `0` leaks |

### 3.2 M10 PDF Corpus (`m9_pdf_eval_v1.json`, `22` quality / `14` security checks, `71` chunks in `rag_fts_m10_db`)

| Metric | Dense-Only (`5436`) | FTS-Only (`5436`) | Delta (FTS − Dense) |
|---|---:|---:|---:|
| **Chunk Hit Rate@1** | `0.8182` | **`1.0000`** | `+0.1818` |
| **Chunk Hit Rate@5** | `1.0000` | `1.0000` | `+0.0000` |
| **Chunk Hit Rate@20** | `1.0000` | `1.0000` | `+0.0000` |
| **Chunk Recall@5** | `0.9545` | **`0.9773`** | `+0.0228` |
| **Chunk Recall@20** | `1.0000` | `1.0000` | `+0.0000` |
| **Chunk MRR@5** | `0.9015` | **`1.0000`** | `+0.0985` |
| **Chunk nDCG@5** | `0.8261` | **`0.9729`** | `+0.1468` |
| **Chunk nDCG@20** | `0.8462` | **`0.9766`** | `+0.1304` |
| **Mean Passage Hit@5** | `0.9545` | **`0.9848`** | `+0.0303` |
| **Candidate Coverage@5 (chunks)** | `35 / 37` (`0.9459`) | **`36 / 37` (`0.9730`)** | `+1` chunk |
| **Candidate Coverage@20 (chunks)** | `37 / 37` (`1.0000`) | `37 / 37` (`1.0000`) | `+0` |
| **`db_ms` Mean / p50 / p95 (`limit=20`)** | `4.152 / 4.057 / 5.122` | `8.851 / 7.359 / 16.714` | `+4.699 ms` mean (`0` `embed_ms`) |
| **Mode A Security Gate** | `14 / 14` | `14 / 14` | `0` leaks |

*(Dense-only `embed_ms` mean was `15.067 ms` on M7 and `17.524 ms` on M10; FTS-only requires `0 ms` query embedding.)*

---

## 4. Complementary Retrieval Examples (Dense vs. FTS)

### FTS Recovers Chunks Missed or Ranked Low by Dense Retrieval
- **`EVAL-ORGB-011`** (*"What is VertexFlow's standard return window for monthly and annual plans?"*, `8e3c7b1a-...` chunk `2`): **Dense `MISS` (rank `#21`, outside top-20)** → **FTS `#1`** (`Standard Return Window` + `monthly` + `annual` exact lexical match).
- **`EVAL-ORGA-004`** (*account lockout duration*, `9d1e6b47-...` chunk `8`): Dense `#6` → **FTS `#1`**.
- **`EVAL-ORGA-010`** (*SLA targets + locked priority*, `c7e4a9f2-...` chunk `3`): Dense `#10` → **FTS `#5`**.
- **`EVAL-ORGB-002`** (*inbound mailbox + confirmation resends*, `7c3e9a1d-...` chunk `8`): Dense `#8` → **FTS `#1`**.
- **`M10-ORGA-001`** (*Packed order cancellation approval*, `ee1e2aba-...` chunk `3`): Dense `#12` → **FTS `#1`**.
- **`M10-ORGB-006`** (*annual leave accrual*, `6bc23c9f-...` chunk `3`): Dense `#6` → **FTS `#2`**.

### Dense Recovers Paraphrases Missed or Ranked Lower by FTS
- **`EVAL-ORGA-014`** (*"Who handles customer threats of lawsuits or billing fraud allegations before anyone replies?"*, `1a6d3f8c-...` chunk `7`): **Dense `#3`** → **FTS `MISS`** (chunk uses `"exceptions"` / non-overlapping framing terms).
- **`EVAL-ORGB-005`** (*"Why would our team's weekend overdue alerts keep firing or service clock appear skewed?"*, `7c3e9a1d-...` chunk `10`): **Dense `#2`** → **FTS `#6`**.
- **`M10-ORGA-011`** (*data access fulfillment & unauthorized staff access*, `a4d9e8b2-...` chunk `6`): **Dense `#4`** → **FTS `#9`**.

**Key Conclusion:** On M7, Dense alone covers `44/45` chunks at `@20` and FTS alone covers `43/45`, while their union covers **`45/45` (`100%`)**, directly motivating **Experiment 2 (RRF)**.

---

## 5. Limitations

1. **English Stemming & Pure Lexical Gaps:** Uses `'english'` dictionary (`websearch_to_tsquery`); pure synonym/paraphrase queries without shared stemmed terms (`EVAL-ORGA-014`) still require dense retrieval.
2. **Scoring Scale Difference:** `ts_rank` values are unbounded non-negative floats (not `[0, 1]` cosine similarity), so dense and FTS scores must not be summed directly without rank fusion (RRF in Exp 2).
3. **Database CPU Cost on Small Corpora:** `db_ms` is ~`8.9–10.0 ms` for FTS vs. ~`4.2 ms` for dense on 71–113 rows due to `ts_rank` computation; however, end-to-end FTS eliminates ~`15–18 ms` of CPU query embedding.
4. **Corpus Size:** Measured on synthetic 10-doc (`113` chunks) and 5-PDF (`71` chunks) corpora; GIN index selectivity benefits increase at larger scale.

---

## 6. Required Production Migration (Deferred Until Exp 1–2 Approval)

Because `idx_kb_fts_en` is an expression index with **zero column changes**, production rollout requires only one Alembic migration step on the backend database (`knowledge_base_articles`):

```sql
-- Run outside a transaction block in production Alembic migration (op.execute with autocommit_block)
CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_kb_fts_en
    ON knowledge_base_articles
    USING GIN (to_tsvector('english', coalesce(title, '') || ' ' || content));
```

- **Compatibility:** Fully compatible with existing `tenant_isolation_policy` RLS, `app_user` role, `PgVectorStore.replace_document_chunks()` (PostgreSQL maintains GIN entries automatically on `DELETE`/`INSERT`), and Shared Team Contract v3.0 §5.
- **No modifications** were made to `5434` (`rag_storage_db`), `5435` (`rag_ingestion_db`), [docker/init-rag-db.sql](../../docker/init-rag-db.sql), or [docker/init-ingestion-db.sql](../../docker/init-ingestion-db.sql) during Experiment 1.
