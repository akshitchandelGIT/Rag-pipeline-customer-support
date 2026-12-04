# M7 Baseline Retrieval Quality & Security Evaluation

**Milestone:** M7 — Retrieval Evaluation Framework  
**Date:** 2026-12-04  
**Experiment ID:** `m7-baseline-v1`  
**Governing Specification:** [SPEC-07-retrieval-evaluation.md](../specs/SPEC-07-retrieval-evaluation.md)  
**Governing Plan:** [07-retrieval-evaluation-plan.md](../plans/07-retrieval-evaluation-plan.md)  
**Dataset:** [kb_eval_v1.json](../../eval/datasets/kb_eval_v1.json) (`version 1.0.0`, `sha256: 68b9967b14bd6759c378bc6b20bd0ff44c2dfa13417dfc1d349c816577781408`)  
**Tracked Baseline Report Directory:** `eval/reports/m7_baseline/` *(ad-hoc/regenerated outputs elsewhere under `eval/reports/*` remain gitignored)*

---

## 1. Purpose & Evaluation Configuration

This document records the empirical Milestone M7 baseline across quality retrieval, descriptive latency telemetry, and multi-tenant authorization security on the current 10-document corpus (`data/raw/`), executed without any modifications to M1–M6 production code (`chunking`, `embeddings`, `storage`) or database schema.

| Parameter                | Verified Baseline Value                                                                                                                                                                                      |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Execution Mode**       | `live_real_evaluation` (real CPU embeddings + live PostgreSQL/pgvector)                                                                                                                                      |
| **Chunking**             | M3 section-aware (`v1.0-section-aware`), **10** documents, **113** natural chunks (`56` Org A, `57` Org B)                                                                                                   |
| **Embedding Model**      | `sentence-transformers/all-MiniLM-L6-v2` (384-d unit-normalized, `max_seq_length=256`, `local_files_only=True`)                                                                                              |
| **Retrieval Engine**     | M6 `PgVectorStore.query_similar()` (`exact_cosine_scan`, SQL pre-filtered by `org_id` + `authorized_tiers`)                                                                                                  |
| **Verified Isolated DB** | `localhost:5434/rag_storage_db` (`verify_isolated_eval_db` passed; `141` total rows present when `m7-baseline-v1` ran due to 28 unrelated test-org rows from M6 pytest fixtures; Org A = `56`, Org B = `57`) |
| **Cutoffs Evaluated**    | $K \in \{1, 3, 5, 10, 20\}$ (retrieved once at `limit=20` per quality query and sliced for each $K$)                                                                                                         |
| **Environment**          | Python `3.10.12`, `Linux-6.8.0-149-generic-x86_64-with-glibc2.35`, `git_commit=4182dd8`                                                                                                                      |

---

## 2. Dataset Composition (`kb_eval_v1.json`)

Ground-truth labels were authored blind before running any retrieval queries by reading the 10 raw documents in `data/raw/` and inspecting deterministic M3 chunk headings (`load_corpus_manifest`), with zero reliance on ephemeral UUID v4 `chunk_id` values (Decision D-004).

- **Quality Cases:** **28** total (**14** Org A *Nexora Cloud* `11111111-1111-4111-8111-111111111111`, **14** Org B *VertexFlow Solutions* `22222222-2222-4222-8222-222222222222`)
  - **By Role / Access Profile:** `End_Customer` (`["public"]`): `10` (`5` Org A, `5` Org B); `Support_Agent` (`["public", "internal_staff"]`): `10` (`5` Org A, `5` Org B); `Org_Admin` (`["public", "internal_staff", "admin_only"]`): `8` (`4` Org A, `4` Org B)
  - **By Category:** `4` each across all 7 categories (`onboarding`, `account_security`, `troubleshooting`, `escalation`, `billing_policy`, `multi_chunk_synthesis`, `paraphrase_semantic`)
  - **By Difficulty:** `easy`: `10`, `medium`: `10`, `hard`: `8`
  - **Corpus Coverage:** **10 / 10** corpus documents covered; **45 / 113** distinct chunks referenced (**42** primary `grade=2`, **3** supporting `grade=1`; **15** multi-chunk cases)
- **Security Cases:** **15** total
  - **`retrieval_filter` (9):** `cross_tenant_isolation` (`2`), `end_customer_tier_boundary` (`2`), `support_agent_tier_boundary` (`2`), `query_text_tenant_role_spoofing` (`1`), `query_text_sql_directive_spoofing` (`1`), `org_admin_cross_tenant_isolation` (`1`)
  - **`validation_rejection` (6):** non-v4 Contract §1 UUIDs (`11111111-1111-1111-1111-111111111111`, `22222222-2222-2222-8222-222222222222`), `malformed_org_id`, `sql_injection_org_id`, `empty_authorized_tiers`, and `unknown_access_tier` (`superadmin`)

---

## 3. Baseline Quality Metrics ($n = 28$ Quality Queries)

*(Verified identical across the Stage 5 initial live evaluation run and the Stage 7 reproducible CLI run `m7-baseline-v1`.)*

### 3.1 Overall Chunk-Level vs. Document-Level Metrics

| Granularity                | Cutoff $K$ | Hit Rate@K | Recall@K | Precision@K |    MRR@K |   nDCG@K |
| -------------------------- | ---------- | ---------: | -------: | ----------: | -------: | -------: |
| **Chunk (graded `{1,2}`)** | `@1`       |   `0.6071` | `0.4464` |    `0.6071` | `0.6071` | `0.6071` |
|                            | `@3`       |   `0.8214` | `0.6667` |    `0.3333` | `0.6905` | `0.6338` |
|                            | `@5`       |   `0.8571` | `0.7679` |    `0.2429` | `0.6976` | `0.6836` |
|                            | `@10`      |   `0.9643` | `0.9464` |    `0.1536` | `0.7125` | `0.7488` |
|                            | `@20`      |   `0.9643` | `0.9643` |    `0.0786` | `0.7125` | `0.7538` |
| **Document (deduped)**     | `@1`       |   `1.0000` | `0.9643` |    `1.0000` | `1.0000` | `1.0000` |
|                            | `@3`       |   `1.0000` | `1.0000` |    `0.8631` | `1.0000` | `1.0000` |
|                            | `@5`       |   `1.0000` | `1.0000` |    `0.7500` | `1.0000` | `1.0000` |
|                            | `@10`      |   `1.0000` | `1.0000` |    `0.5012` | `1.0000` | `1.0000` |
|                            | `@20`      |   `1.0000` | `1.0000` |    `0.3750` | `1.0000` | `1.0000` |

- **Mean Similarity Margin (top-20, `defined = 27`):** `0.0205` (`None` on `EVAL-ORGB-011` where the target chunk did not appear in top-20)
- **Mean Passage Anchor Hit@5:** `0.7917`

### 3.2 Segmented Breakdowns (Chunk-Level Highlights; Document `HR@1 = 1.0000`, `MRR@5 = 1.0000` Across All Slices)

| Dimension      | Slice ($n$)                   |     HR@1 |     HR@3 |     HR@5 | Recall@5 | Recall@10 |    MRR@5 |   nDCG@5 |    Margin | Passage@5 |
| -------------- | ----------------------------- | -------: | -------: | -------: | -------: | --------: | -------: | -------: | --------: | --------: |
| **Tenant**     | Org A `11111111...` ($14$)    | `0.7143` | `0.8571` | `0.8571` | `0.8095` |  `1.0000` | `0.7857` | `0.7712` |  `0.0382` |  `0.8214` |
|                | Org B `22222222...` ($14$)    | `0.5000` | `0.7857` | `0.8571` | `0.7262` |  `0.8929` | `0.6095` | `0.5960` |  `0.0014` |  `0.7619` |
| **Category**   | `paraphrase_semantic` ($4$)   | `1.0000` | `1.0000` | `1.0000` | `1.0000` |  `1.0000` | `1.0000` | `0.9910` |  `0.1311` |  `1.0000` |
|                | `troubleshooting` ($4$)       | `1.0000` | `1.0000` | `1.0000` | `1.0000` |  `1.0000` | `1.0000` | `0.9626` |  `0.1253` |  `1.0000` |
|                | `onboarding` ($4$)            | `0.7500` | `1.0000` | `1.0000` | `0.8750` |  `1.0000` | `0.8333` | `0.7783` |  `0.0835` |  `0.8750` |
|                | `multi_chunk_synthesis` ($4$) | `0.5000` | `1.0000` | `1.0000` | `0.6250` |  `0.8750` | `0.7083` | `0.5951` | `-0.0105` |  `0.6667` |
|                | `escalation` ($4$)            | `0.2500` | `0.7500` | `1.0000` | `0.8750` |  `1.0000` | `0.5083` | `0.5656` | `-0.0538` |  `0.8750` |
|                | `account_security` ($4$)      | `0.5000` | `0.5000` | `0.5000` | `0.5000` |  `1.0000` | `0.5000` | `0.5000` | `-0.0021` |  `0.6250` |
|                | `billing_policy` ($4$)        | `0.2500` | `0.5000` | `0.5000` | `0.5000` |  `0.7500` | `0.3333` | `0.3927` | `-0.1804` |  `0.5000` |
| **Difficulty** | `easy` ($10$)                 | `0.5000` | `0.7000` | `0.7000` | `0.7000` |  `0.9000` | `0.5667` | `0.6044` |  `0.0045` |  `0.7000` |
|                | `medium` ($10$)               | `0.7000` | `0.9000` | `0.9000` | `0.8500` |  `1.0000` | `0.7833` | `0.7515` |  `0.0328` |  `0.9000` |
|                | `hard` ($8$)                  | `0.6250` | `0.8750` | `1.0000` | `0.7500` |  `0.9375` | `0.7542` | `0.6977` |  `0.0230` |  `0.7708` |
| **Role/Tier**  | `End_Customer` ($10$)         | `0.7000` | `0.8000` | `0.8000` | `0.7500` |  `1.0000` | `0.7333` | `0.7113` |  `0.0722` |  `0.8000` |
|                | `Support_Agent` ($10$)        | `0.6000` | `0.9000` | `1.0000` | `0.8333` |  `0.9500` | `0.7533` | `0.7077` |  `0.0344` |  `0.8500` |
|                | `Org_Admin` ($8$)             | `0.5000` | `0.7500` | `0.7500` | `0.7083` |  `0.8750` | `0.5833` | `0.6188` | `-0.0733` |  `0.7083` |

### 3.3 Descriptive Latency Telemetry (`m7-baseline-v1`, 3 Rounds × 28 Queries at `limit=5`)

- **Model Load Time (one-time):** `645.58 ms` | **Warm-Up Pass (un-timed):** `29.041 ms`

| Stage      | Samples | Min (ms) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |
| ---------- | ------: | -------: | --------: | -------: | -------: | -------: |
| `embed_ms` |    `84` | `10.026` |  `15.498` | `14.514` | `20.287` | `55.528` |
| `db_ms`    |    `84` |  `2.948` |   `3.905` |  `3.643` |  `5.224` |  `8.691` |
| `total_ms` |    `84` | `13.205` |  `19.403` | `18.407` | `25.162` | `61.194` |

*(Note: Stage 5's earlier isolated run on Dec 1 showed similar single-client magnitudes: `embed p50/p95 = 17.221/22.520 ms`, `db p50/p95 = 7.596/14.524 ms`, `total p50/p95 = 25.415/33.336 ms`. All 3-round timings are **descriptive telemetry only**, not SLA benchmarks.)*

### 3.4 Qualitative Error Analysis (12 / 28 Flagged Cases at $K=5$)

1. **Top-20 Complete Miss (`1` case — `EVAL-ORGB-011`):** Chunk `8e3c7b1a[2]` (`Standard Return Window`) uses *"Monthly subscribers ... 7 days ... Annual subscribers ... 21 days"* without repeating `"VertexFlow"` or `"plans"`, whereas `Purpose` (`0.5565`) and `Scope` (`0.5476`) match query framing words directly and dominate top ranks.
2. **Top-5 Miss Recovered by `@10` (`3` cases — `EVAL-ORGA-004`, `EVAL-ORGA-011`, `EVAL-ORGB-004`):** `HR@5 = 0.0`, `Recall@10 = 1.0`. Boilerplate framing (`Scope`, `Purpose`, `Recovery Limitations`) outranks specific policy/troubleshooting subsections under pure dense cosine similarity.
3. **Partial Multi-Chunk Recall at `@5` (`5` cases — `EVAL-ORGA-010`, `EVAL-ORGB-002`, `EVAL-ORGB-009`, `EVAL-ORGB-010`, `EVAL-ORGB-013`):** At least one target chunk lands in top-5 while secondary/cross-document clauses drop to ranks `6–20` (`Recall@20 = 1.0` for all 5).
4. **Rank 3 First-Hit (`MRR@5 = 0.3333`) with `Recall@5 = 1.0` (`3` cases — `EVAL-ORGB-001`, `EVAL-ORGB-008`, `EVAL-ORGB-012`):** `Introduction`, `Expected Outcomes`, `Scope`, and `Purpose` boilerplate displace target sections from rank 1 to rank 3.

**Key Takeaway for M8:** Document-level retrieval is `1.0000` at Rank 1 across all 28 queries, while chunk-level `HR@1` (`0.6071`) and `HR@5` (`0.8571`) are primarily bottlenecked by introductory `Purpose`/`Scope` sections outranking concrete policy/SOP subsections—motivating hybrid retrieval (lexical + dense) and/or second-stage reranking in M8+.

---

## 4. Security Evaluation Results (Zero Leakage & Fail-Closed Separation)

Security checks are strictly separated into **read-only Mode A reporting** and **stateful Mode B isolated pytest probes**:

### 4.1 Read-Only Mode A Security Suite (Included in CLI `security_report.json`)
Executed read-only against `localhost:5434/rag_storage_db` (`m7-baseline-v1`):
- **Overall Result:** **`15 / 15` PASSED (`all_passed = True`)**
- **Leakage & Integrity Counters:** `cross_tenant_leakage_count = 0`, `unauthorized_tier_leakage_count = 0`, `forbidden_doc_leakage_count = 0`, `unverified_doc_leakage_count = 0`, `validation_bypass_count = 0`, `quality_sanity_violations = 0`
- **Category Breakdown:** `tenant_isolation` (`3/3`), `access_tier_authorization` (`4/4`), `spoofing_defenses` (`2/2`), `validation_rejection` (`6/6`)
- **Mode B Status in CLI Artifacts:** Explicitly marked `status = "not_run_in_readonly_report"` so report generation never performs stateful database writes.

### 4.2 Separately Executed Mode B Live Stateful Probes (`tests/test_m7_evaluation.py`)
Executed via `pytest` strictly against `verify_isolated_eval_db()`-verified `localhost:5434/rag_storage_db` with fresh UUID v4 temp records and verified `finally` cleanup (`0` leftover temp orgs/chunks):
1. **SQL Prefilter Proof (`test_mode_b_sql_prefilter_before_limit`):** **PASS** — Returned all `3` authorized `public` chunks (sim `~0.5`) despite `admin_only` and foreign-tenant chunks at sim `~1.0`, proving SQL `WHERE` filtering executes before `LIMIT 3`.
2. **PostgreSQL RLS Probe (`test_mode_b_rls_app_user_isolation`):** **PASS** — Unset `app.current_org_id` under non-superuser `app_user` returned `0` rows; `set_tenant_session_context()` strictly isolated tenant rows.
3. **Content-Injection Isolation Probe (`test_mode_b_content_injection_data_vs_control_isolation`):** **PASS** — Chunk text embedding `SET app.current_org_id` / `UPDATE` directives returned inertly as `public` data and did not alter session state, access tiers, or follow-up pooled queries *(evaluates retrieval/DB data-vs-control isolation only, not general LLM prompt-injection resistance)*.

---

## 5. Automated Test Verification Summary

- **M7 Evaluation Suite (`tests/test_m7_evaluation.py`):** **`47 / 47` passed** (`45` subtests passed, `0` skipped in `6.94s`)
  - **43 Tier 1 Offline Unit Tests:** Dataset schema/UUID/manifest validation, pure IR metric math & deduplication, runner with `DeterministicMockEmbeddingClient` + mock stores (including leak/unmapped-doc negative gates), DB guard config checks, HTML XSS escaping, incomplete-report handling, JSON/CSV serialization, and CLI exit codes (`0`/`1`/`2`).
  - **4 Tier 2 Live DB & Real-Model Tests:** Live 15-case Mode A suite + all 3 live Mode B isolated DB probes.
- **Full Repository Regression Suite (`.venv/bin/python3 -m pytest -q`):** **`278 passed, 45 subtests passed in 21.65s`** (`231` existing M1–M6 tests + `47` M7 tests; `0` failed, `0` skipped).

---

## 6. Limitations & Scope Guardrails

1. **Small Synthetic Corpus:** Evaluation reflects **10** synthetic Markdown docs (**113** chunks) across **2** tenants; high doc-level scores and single-client latencies do not imply production readiness or behavior at $10^4+$ chunks without ANN indexing (`M6-FU-02`).
2. **Descriptive Latency Only:** Three-round timings on one local CPU process (`latency_note: "descriptive_only_not_sla_benchmark"`) are descriptive baseline telemetry, not SLA guarantees.
3. **Security Claim Scope:** Mode A and Mode B verify `PgVectorStore` SQL prefiltering, RLS `app_user` isolation, and DB data-vs-control separation assuming verified auth context; they do not test backend JWT auth middleware or LLM generation prompt injection.

---

## 7. Exact Reproduction Commands

```bash
# 1. Offline dataset schema & corpus-manifest validation
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only

# 2. Read-only live quality + Mode A security evaluation & artifact generation
.venv/bin/python3 -m src.rag.evaluation.cli \
  --dataset eval/datasets/kb_eval_v1.json \
  --data-dir data/raw \
  --mode all \
  --output-dir eval/reports/m7_baseline \
  --experiment-id m7-baseline-v1

# 3. Pure offline report regeneration from saved JSON artifacts (zero DB/model contact)
.venv/bin/python3 -m src.rag.evaluation.cli \
  --from-artifacts-dir eval/reports/m7_baseline \
  --output-dir eval/reports/m7_baseline_regen

# 4. Isolated Mode B stateful DB security probes (pytest)
.venv/bin/python3 -m pytest tests/test_m7_evaluation.py -k mode_b -v

# 5. Complete repository regression suite (M1-M7)
.venv/bin/python3 -m pytest -q
```
