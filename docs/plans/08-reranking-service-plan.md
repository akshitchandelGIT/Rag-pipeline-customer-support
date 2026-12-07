# Milestone M8: Reranking Service — Reconnaissance and Implementation Plan

- **Milestone:** M8 — Independent Reranking Service & RAG Client Integration
- **Author:** Akshit Chandel (RAG & Knowledge Base Track)
- **Status:** Approved Plan (Stage 0 Specification Phase Authorized)
- **Repository Branch / State Verified:** `feature/m8-reranking-service` (`HEAD` `99c2d15`, clean working tree except for this uncommitted M8 plan)
- **Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §3 & §5)
- **Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization)
- **Baseline Reference:** Milestone M7 Empirical Baseline ([07-baseline-retrieval-evaluation.md](../experiments/07-baseline-retrieval-evaluation.md), `eval/reports/m7_baseline/`)
- **Proposed RAG-Side Client Package:** `src/rag/reranking/`
- **Proposed Independent Service Directory:** `services/reranking-service/`
- **Date:** 2026-12-05

---

## Executive Reconnaissance Summary

Repository inspection on `feature/m8-reranking-service` (`HEAD` `99c2d151987cc0fcb3d335656b11c1620f1ef82e`; this M8 plan document is currently uncommitted and remains uncommitted until approved) confirms:
- **Implemented Core (`src/rag/`):** Four cleanly decoupled packages exist: `chunking/` (M3), `embeddings/` (M4–M5), `storage/` (M6), and `evaluation/` (M7), backed by `278` repository tests (`pytest`).
- **Missing Orchestration Layer:** There is no unified `src/rag/retrieval/` or `retrieve_kb` facade in this repo yet. Currently, `src/rag/evaluation/runner.py` (`RetrievalEvaluator`) calls `EmbeddingPipeline.embed_query()` and `PgVectorStore.query_similar()` directly.
- **No Existing FastAPI or HTTP Client Code:** Root `requirements.txt` contains only ML/PyTorch (for M5 embeddings) and PostgreSQL/`pgvector` packages (`sentence-transformers>=3.0.0,<3.4.0`, `transformers>=4.40.0,<4.48.0`, `torch>=2.2.0,<2.6.0` installed as `2.5.1+cpu`, `psycopg[binary]`, `psycopg-pool`, `pgvector`). FastAPI, Uvicorn, Pydantic, and `httpx` are not yet present in root `requirements.txt` or `.venv`.
- **Hardware & Runtime Environment:** Local development runs on CPU-only PyTorch (`torch 2.5.1+cpu`) on an 8-thread Intel Core i5-10300H with 15 GiB RAM; only `sentence-transformers/all-MiniLM-L6-v2` is currently cached in `~/.cache/huggingface/hub/`.
- **Empirical Motivation from M7 Baseline (`m7-baseline-v1`):**
  - Document-level retrieval already achieves **`HR@1 = 1.0000`** and **`MRR@5 = 1.0000`** across all `28` quality queries.
  - Chunk-level retrieval achieves **`HR@1 = 0.6071`**, **`HR@5 = 0.8571`**, **`Recall@5 = 0.7679`**, **`MRR@5 = 0.6976`**, and **`nDCG@5 = 0.6836`**, while **`HR@10 = 0.9643`**, **`Recall@10 = 0.9464`**, and **`Recall@20 = 0.9643`**.
  - Qualitative error analysis in M7 showed `12 / 28` flagged cases at `K = 5` were primarily caused by introductory boilerplate chunks (`Purpose`, `Scope`, `Introduction`) outranking concrete policy/SOP subsections, with `8` cases recovering relevant chunks between ranks `6–20` and `3` cases sitting at rank `3` behind boilerplate intros.
  - One query (`EVAL-ORGB-011`) missed top-20 entirely under pure dense cosine similarity; second-stage reranking over top-20 cannot recover chunks absent from stage-1 candidates (highlighting the boundary between M8 reranking and future hybrid/sparse retrieval).

### Architectural Design Issues Identified During Reconnaissance

1. **Score Semantics Mismatch (`KBArticleResult.similarity_score` vs. Cross-Encoder Logits):**
   - `PgVectorStore.query_similar()` returns `KBArticleResult` objects whose `similarity_score` is cosine similarity in `[0.0, 1.0]` (rounded to 4 decimals).
   - Cross-encoders such as `cross-encoder/ms-marco-MiniLM-L-6-v2` output **unbounded raw logits** (commonly negative for non-relevant passages, positive for relevant ones). Overwriting `KBArticleResult.similarity_score` directly with a raw logit would violate `KBArticleResult`'s cosine similarity contract and distort similarity-margin diagnostics.
   - **Design Resolution:** Preserve `retrieval_score` (`KBArticleResult.similarity_score`) untouched on `RerankedResult` and store `rerank_score` (raw logit), `original_rank`, and `rerank_rank` as distinct fields.
2. **Candidate Over-Fetching Requirement (`candidate_k` vs. `top_k`):**
   - Reranking only `limit=5` candidates can never improve `HR@5` or `Recall@5`. To promote relevant chunks currently landing in ranks `6–20` (`HR@5 = 0.8571` $\to$ `HR@20 = 0.9643`), stage-1 retrieval must fetch `candidate_k` (e.g., `20`, configurable) and pass all `N` candidates to the reranker, which returns the top `top_k` (e.g., `5` for production, or `None`/all `20` for M7 multi-cutoff evaluation).
3. **Minimal Payload & Client-Side Authoritative Reconstruction:**
   - The reranking service only needs `(query, candidate.content)` and `candidate_index` to score and reorder candidates. Blindly sending and echoing arbitrary `metadata` dictionaries or authorization fields (`access_level`, `document_id`, `chunk_index`, `title`, `retrieval_score`) increases payload exposure and creates unnecessary tampering surface.
   - **Design Resolution:** Send **only** `query`, optional `top_k`, and `[{candidate_index, content}]`. Keep the authoritative `KBArticleResult` objects in the RAG client, verify returned `candidate_index` validity, uniqueness, and expected count, and reconstruct final `RerankedResult` objects strictly from the authoritative local `KBArticleResult` instances.
4. **Hyphenated Service Directory vs. Python Imports (`services/reranking-service/`):**
   - `services/reranking-service/` contains a hyphen (`-`), which cannot be imported directly as a Python module. Service source code should live under `services/reranking-service/app/` (with `services/reranking-service/tests/`), runnable independently from `services/reranking-service/` without any Python imports shared with `src/rag/`.
5. **Blocking Async Event Loop in FastAPI:**
   - PyTorch `CrossEncoder.predict()` is synchronous and CPU-bound. Defining the `/v1/rerank` handler as `async def` calling `CrossEncoder.predict()` directly would block the Uvicorn event loop and stall `/health/live` probes. The FastAPI endpoint must use a synchronous `def` route (or explicit threadpool offloading) plus a concurrency semaphore/guard.
6. **Port Collision Avoidance:**
   - Host PostgreSQL uses `5432`, backend PostgreSQL uses `5433`, RAG `pgvector` uses `5434`, and the external Backend FastAPI service typically uses `8000`. The reranking service should default to **`127.0.0.1:8001`** (configurable via `RERANKER_PORT`).

---

## 1. Objective and Scope

### 1.1 Objective
Design and plan a **separate, independently deployable second-stage reranking microservice** (`services/reranking-service/`) and a **strictly decoupled RAG-side client subsystem** (`src/rag/reranking/`) that improve chunk-level relevance ordering over candidates retrieved by `PgVectorStore.query_similar()`, while preserving all multi-tenant isolation, candidate-identity integrity, and access-control invariants and enabling reproducible before/after benchmarking against the Milestone M7 baseline.

### 1.2 In-Scope (Current M8 Implementation)
1. **RAG-Side Reranking Client Subsystem (`src/rag/reranking/`):**
   - Protocol/ABC (`BaseRerankerClient`), configuration (`RerankerConfig`), typed request/response models (`RerankItemScore`, `RerankedResult`, `RerankBatchResult`, `TwoStageRetrievalResult`), exception hierarchy (`RerankerError` subclasses), offline deterministic mock client (`MockRerankerClient`), `httpx`-based HTTP client (`HttpRerankerClient`), and composable two-stage retrieval helper (`RerankingRetriever`) composing `EmbeddingPipeline`, `PgVectorStore`, and `BaseRerankerClient`.
2. **Independent FastAPI Reranking Service (`services/reranking-service/`):**
   - Standalone FastAPI application with `/v1/rerank`, `/health/live`, and `/health/ready` endpoints.
   - Cross-encoder model loading and startup/shutdown lifecycle via FastAPI `lifespan`.
   - Strict minimal-field Pydantic validation, bounded payload limits, Contract §3-compatible error envelopes, secure-by-default service-to-service authentication, privacy-safe structured telemetry, standalone `requirements.txt`, `Dockerfile`, `docker-compose.yml`, and standalone service tests.
3. **Evaluation Integration & M7 Baseline Comparison (`src/rag/evaluation/`):**
   - Backward-compatible optional reranker integration supporting controlled Mode A (original retrieval without reranking) vs. Mode B (retrieval followed by reranking) evaluation on `eval/datasets/kb_eval_v1.json`, including candidate-set preservation checks and delta comparisons against `eval/reports/m7_baseline/`.
4. **Two-Tier Testing & Documentation:**
   - Offline mocked unit/API tests (zero network, zero model download) and live service + DB integration tests.

### 1.3 Explicit Non-Goals & Future Integration Boundaries

#### Current M8 Implementation vs. Future Integration
| Scope | Included in M8 | Deferred to Future Integration (Outside M8) |
|---|---|---|
| **Storage & Embeddings** | Existing standalone `PgVectorStore` (`src/rag/storage/`) and `EmbeddingPipeline` (`src/rag/embeddings/`) | Backend-owned database migrations or shared-DB runtime wiring |
| **Retrieval & Reranking** | New `src/rag/reranking/` client + `RerankingRetriever` + independent `services/reranking-service/` HTTP service | Backend retrieval HTTP API wrapper (`retrieve_kb` endpoint) |
| **Auth & Identity** | Service-to-service shared token between RAG client and reranking service; caller supplies verified `(org_id, authorized_tiers)` | Backend-owned trusted identity, JWT validation, `/auth/me` role/tier resolution |
| **External Callers** | Clean Python interface (`RerankingRetriever`) consumable by evaluation CLI or future callers | LangGraph orchestrator integration, MCP server tools, MCP-specific adapters |

#### Agreed Ownership Boundary
- The **LangGraph orchestrator** is the external caller of our RAG capability.
- **Our RAG capability** owns the retrieval and reranking sequence (`embed_query` $\to$ `PgVectorStore.query_similar` $\to$ `HttpRerankerClient.rerank`) and returns ranked chunks to the orchestrator.
- **MCP integration and MCP-specific code** are outside M8 scope.
- **LangGraph/orchestrator implementation and modifications** are outside M8 scope.
- M8 **must not** depend on future backend API availability and **must not** introduce dependencies on MCP or LangGraph.
- M8 **must not** modify `src/rag/chunking/`, `src/rag/embeddings/`, `src/rag/storage/` (`PgVectorStore`), `eval/datasets/kb_eval_v1.json`, or `eval/reports/m7_baseline/*`.
- Hybrid/BM25 sparse retrieval and HNSW indexing remain deferred so M8 isolates the pure effect of second-stage cross-encoder reranking.

---

## 2. Proposed Architecture

The system follows a strict **two-stage retrieve-then-rerank** architecture across a clean HTTP/JSON process boundary:

```text
External Caller (Evaluation CLI / Future Orchestrator via RAG Capability)
  │  verified context: (query, org_id, authorized_tiers)
  ▼
[Stage 1: Trusted RAG Core — In-Process]
  ├── EmbeddingPipeline.embed_query(query)              ──▶ 384-d unit vector (all-MiniLM-L6-v2)
  └── PgVectorStore.query_similar(..., limit=candidate_k)
        SQL: WHERE org_id = $1 AND access_level = ANY($2) ORDER BY <=> LIMIT candidate_k
        returns authoritative KBArticleResult[0..N-1] (N <= candidate_k, e.g., 20)
  │
  ▼  RerankingRetriever / HttpRerankerClient (src/rag/reranking/)
  │  - Retains authoritative KBArticleResult[0..N-1] locally in memory
  │  - Sends ONLY query, optional top_k, and [{candidate_index: i, content: c.content}]
  │  - Headers: X-Request-ID, Authorization: Bearer <token> (when configured)
  │
  ▼  HTTP POST /v1/rerank  (JSON over localhost / private Docker network)
  │
[Stage 2: Independent Reranking Service — Separate Process / Container]
  └── FastAPI App (services/reranking-service/app/)
        ├── Internal Service Token Auth & Request Validation (Pydantic v2)
        ├── CrossEncoderManager (cross-encoder/ms-marco-MiniLM-L-6-v2 on CPU)
        ├── Scores (query, candidate.content) pairs in torch.inference_mode()
        └── Returns ONLY [{candidate_index, rerank_score, rerank_rank}] sorted descending
  │
  ▼  Client-Side Verification & Authoritative Reconstruction (src/rag/reranking/)
  │  - Verifies expected result count, valid integer index bounds [0..N-1], and uniqueness
  │  - Rejects unknown, duplicate, or out-of-range candidate_index values (fail-closed)
  │  - Reconstructs RerankedResult[] strictly from authoritative local KBArticleResult[idx]
  │  - Preserves retrieval_score (cosine) intact; stores rerank_score separately
```

### Architectural Boundary Rules
1. **Zero Cross-Package Imports:** `src/rag/reranking/` communicates with `services/reranking-service/` **exclusively via HTTP JSON API** (or an injected `BaseRerankerClient` test double). Neither package may import Python modules from the other.
2. **Pre-Rerank Security Enforcement (Decision D-003 Preserved):** Tenant isolation (`org_id`) and RBAC tier filtering (`authorized_tiers`) happen **100% before reranking** inside `PgVectorStore.query_similar()`. The reranker never sees `org_id`, `authorized_tiers`, or unauthorized chunks.
3. **Stateless Reranker:** `services/reranking-service/` holds only the loaded model weights in memory; it has no database connections, no disk persistence of request payloads, and no cross-request text cache.

---

## 3. RAG Client vs. Reranking Service Responsibilities

| Responsibility | RAG-Side Client (`src/rag/reranking/`) | Independent Service (`services/reranking-service/`) |
|---|---|---|
| **Primary Role** | Orchestrate Stage-1 retrieval + Stage-2 HTTP reranking; enforce candidate & metadata integrity | Serve cross-encoder relevance scoring over HTTP |
| **Tenant & Tier Auth** | Receives verified `org_id` & `authorized_tiers`; calls `PgVectorStore.query_similar` | **None** — never validates users, never resolves `org_id`/tiers, never receives `access_level` |
| **Data Access** | Reads via `PgVectorStore` (Stage 1) | **None** — zero DB drivers, zero corpus access |
| **Input Preparation** | Retains authoritative `KBArticleResult[]` locally; sends only `query`, `top_k`, and `[{candidate_index, content}]`; short-circuits `0` candidates locally | Validates JSON schema, non-empty query, candidate count bounds (`<= max_candidates`), unique sequential/non-negative `candidate_index`, and text lengths |
| **Model Inference** | **None** (no `CrossEncoder` dependency or reranker weights on client side) | Loads `CrossEncoder` during `lifespan`; runs batched `(query, content)` scoring on CPU/GPU |
| **Ordering & `top_k`** | Sends `candidate_k` items (e.g., 20); passes optional `top_k`; validates returned count | Computes finite `rerank_score` per candidate, sorts deterministically `(-rerank_score, candidate_index)`, slices `[:top_k]` if specified |
| **Identity & Metadata Integrity** | Verifies every `candidate_index` is valid, unique, in `[0..N-1]`, and matches expected count; reconstructs `RerankedResult[]` strictly from local `KBArticleResult` objects; preserves `retrieval_score` separately from `rerank_score` | Returns only `{candidate_index, rerank_score, rerank_rank}` — cannot introduce, remove, or alter `document_id`, `chunk_index`, `chunk_id`, `title`, `access_level`, or `retrieval_score` |
| **Resilience & Timeouts** | Enforces `httpx` connect/read timeouts, bounded transient retries (`502/503/504`/transport), explicit strict vs. configurable fallback policy | Bounds concurrent inference (sync threadpool + semaphore), enforces max payload/candidate caps, exposes `/health/live` & `/health/ready` |
| **Logging & Privacy** | Logs latency, candidate counts, status codes, `request_id`; **never** logs query/chunk text or secrets | Logs `request_id`, `candidate_count`, `top_k`, `inference_ms`, status; **never** logs query/chunk text or auth tokens |

---

## 4. Recommended Reranking Model and Justification

### 4.1 Cross-Encoder vs. Bi-Encoder Rationale
Our existing M5 embedding model (`all-MiniLM-L6-v2`) is a **bi-encoder**: query and chunk are embedded independently into 384-d vectors and compared via cosine dot product. While fast for searching large tables, bi-encoders cannot perform token-level cross-attention between query terms and passage details. As seen in M7 baseline results (`EVAL-ORGA-004`, `EVAL-ORGA-011`, `EVAL-ORGB-001`, `EVAL-ORGB-008`), short boilerplate chunks (`Purpose`, `Scope`, `Introduction`) share high-level domain vocabulary with queries and outrank specific policy subsections.

A **cross-encoder** concatenates `[CLS] query [SEP] candidate_content [SEP]` and runs full self-attention across all query and passage tokens simultaneously before outputting a scalar relevance logit. Because cross-attention scales linearly with the small candidate pool (`N <= 20`) rather than corpus size, it is ideal as a Stage-2 reranker.

### 4.2 Candidate Models Evaluated

| Model | Backbone / Size | Max Tokens | Language / Training | CPU Inference Profile | Pros & Cons for M8 |
|---|---|---|---|---|---|
| **`cross-encoder/ms-marco-MiniLM-L-6-v2`** *(Recommended Default)* | 6-layer MiniLM (~22.7M params, ~80–90 MB) | `512` | English, MS MARCO passage ranking | Fast on 8-thread CPU (`torch 2.5.1+cpu`); single small batch for `N=20` | **Best latency/quality/footprint balance**; same MiniLM family as `all-MiniLM-L6-v2`; supported natively by `sentence_transformers.CrossEncoder` with `local_files_only`. Outputs raw logits (uncalibrated). |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | 12-layer MiniLM (~33M params) | `512` | English, MS MARCO | ~2x slower CPU inference than L-6 | Slightly stronger capacity on complex queries, higher CPU latency; easy drop-in benchmark via `RERANKER_MODEL_NAME`. |
| `cross-encoder/ms-marco-TinyBERT-L-2-v2` | 2-layer TinyBERT (~4.4M params) | `512` | English, MS MARCO | Fastest on CPU | Noticeably weaker semantic discrimination on nuanced policy/SOP distinctions; unnecessary given small `N=20`. |
| `BAAI/bge-reranker-base` / `bge-reranker-v2-m3` | XLM-RoBERTa (~278M / ~568M params) | `512` / `8192` | Multilingual / BGE | Heavy RAM (~1.1–2.2 GB) and high CPU latency (hundreds of ms to >1s per query) | Strong multilingual & long-context accuracy, but unnecessary overhead for English-only 38–169-token M3 chunks on CPU-only hosts. |

### 4.3 Selection & Input Formatting Decision
- **Selected Default Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (configurable via `RERANKER_MODEL_NAME`, not hardcoded).
- **CPU vs. GPU Execution:** Default `RERANKER_DEVICE=cpu` (matching our verified `torch==2.5.1+cpu` environment), running inside `torch.inference_mode()`. Supports `cuda` or `auto` via config when GPU hosts are used later.
- **Chunk Text Input Formatting:** M3 chunks already embed the contextual breadcrumb header inside `content` (e.g., `[Document: Refund Eligibility and Approval Policy > Refund Eligibility > Standard Refund Window]\n...`). The reranker scores `(query, candidate.content)` directly without duplicating `title` by default.
- **Sequence Length & Truncation Handling:** `ms-marco-MiniLM-L-6-v2` supports `max_length=512` tokens (double the 256-token limit of `all-MiniLM-L6-v2`). All 113 current corpus chunks are `<= 169` estimated tokens, so `(query, chunk)` pairs fit cleanly without truncation in the current corpus. For larger future chunks, `CrossEncoder(..., max_length=512)` truncates safely at the tokenizer level (preferring passage-side truncation `"only_second"` where supported, and logging a content-free `reranker_input_truncated` warning if observed).
- **Score Semantics:** Expose raw cross-encoder logit as `rerank_score` (primary sorting key), while preserving `retrieval_score` (`KBArticleResult.similarity_score`) intact on the client-reconstructed `RerankedResult`.

---

## 5. API Design (`services/reranking-service/`)

All HTTP error responses adhere to Shared Team Contract v3.0 §3 error envelope:
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Human-readable error description without sensitive payload echo.",
    "details": null
  }
}
```

### 5.1 Health & Readiness Endpoints & Exposure Policy (Aligned with Contract §3C)

1. **`GET /health/live`**
   - **Authentication & Exposure:** Unauthenticated liveness probe intended for container orchestrator healthchecks and local/private network monitoring. Must never access the model, disk, or DB, and returns no configuration or tenant data.
   - **Response (`200 OK`):**
     ```json
     {"status": "alive"}
     ```

2. **`GET /health/ready`**
   - **Authentication & Exposure:** Unauthenticated readiness probe intended for container orchestrator readiness gates and RAG-client pre-flight readiness checks on internal/private networks (in production ingress, `/health/*` routes should not be exposed to the public internet). Returns non-sensitive model readiness metadata only; zero secrets, zero tenant IDs, and zero request payloads.
   - **Response (`200 OK` when model loaded):**
     ```json
     {
       "status": "ready",
       "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
       "device": "cpu",
       "max_length": 512
     }
     ```
   - **Response (`503 SERVICE_UNAVAILABLE` when model not loaded or shutting down):**
     ```json
     {
       "error": {
         "code": "SERVICE_UNAVAILABLE",
         "message": "Reranking model is not loaded.",
         "details": null
       }
     }
     ```

### 5.2 Reranking Endpoint: `POST /v1/rerank`

- **Authentication:** Required whenever `RERANKER_AUTH_REQUIRED=true` (the secure default). Callers must pass `Authorization: Bearer <token>` or `X-Internal-Service-Token: <token>`, validated with `hmac.compare_digest`. Missing or invalid credentials return `401 UNAUTHORIZED` with the Contract §3 error envelope. Unauthenticated requests are allowed **only** in explicit local development mode (`RERANKER_AUTH_REQUIRED=false` with `RERANKER_ENV=development`).
- **Headers:**
  - `Content-Type: application/json`
  - `X-Request-ID: <uuid>` (optional correlation ID; generated if omitted and echoed in response header & body)
  - `Authorization: Bearer <token>` or `X-Internal-Service-Token: <token>`

- **Request Schema (`RerankRequest`) — Minimal Required Fields Only:**
  ```json
  {
    "query": "What is the refund window for monthly vs annual plans?",
    "top_k": 5,
    "candidates": [
      {
        "candidate_index": 0,
        "content": "[Document: Refund Eligibility and Approval Policy > Standard Refund Window]\nMonthly plans..."
      },
      {
        "candidate_index": 1,
        "content": "[Document: Refund Eligibility and Approval Policy > Purpose]\nThis policy defines..."
      }
    ]
  }
  ```
  - **Why Minimal Fields:** Arbitrary `metadata` dictionaries, `document_id`, `chunk_index`, `chunk_id`, `title`, `access_level`, and `retrieval_score` are **not** sent to the reranking service because the cross-encoder requires only `(query, content)` and `candidate_index`. Keeping authorization and document metadata out of the rerank wire payload prevents metadata leakage, eliminates echo tampering surface, and guarantees the service cannot mutate candidate identities.
  - **Validation Rules:**
    - `query`: required non-empty, non-whitespace string (`min_length=1`, `max_length=4096` chars).
    - `top_k`: optional `int | null` (strictly reject `bool`). If provided, must satisfy `1 <= top_k <= max_candidates`. If `null`/omitted, returns all `len(candidates)` items sorted. If `top_k > len(candidates)`, returns `min(top_k, len(candidates))` items.
    - `candidates`: list of candidate objects, `0 <= len(candidates) <= max_candidates` (default `max_candidates=50`, configurable). If `candidates=[]`, service returns `200 OK` with `results=[]` (and RAG client short-circuits `len == 0` locally to avoid an unnecessary HTTP call).
    - Per candidate (`RerankCandidateIn`):
      - `candidate_index`: required non-negative `int` (strictly reject `bool`), unique across `candidates` in the request.
      - `content`: required non-empty, non-whitespace `str` (`<= max_content_chars`, default `16384`).
      - Unknown extra fields rejected (`extra="forbid"` in Pydantic v2) so callers cannot accidentally leak arbitrary metadata dictionaries over the boundary.

- **Response Schema (`RerankResponse`, `200 OK`):**
  ```json
  {
    "request_id": "e1b8e9a0-...",
    "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "candidate_count": 20,
    "returned_count": 5,
    "inference_ms": 42.318,
    "results": [
      {
        "candidate_index": 0,
        "rerank_score": 6.4821,
        "rerank_rank": 1
      },
      {
        "candidate_index": 1,
        "rerank_score": -4.1120,
        "rerank_rank": 2
      }
    ]
  }
  ```
- **Deterministic Sorting Tie-Breaker:** Sort by `(-rerank_score, candidate_index)` so equal scores deterministically preserve Stage-1 retrieval rank order.
- **Error Status Codes (Contract §3 Envelope):**
  - `401 UNAUTHORIZED`: Missing or invalid service token when authentication is required.
  - `422 VALIDATION_ERROR`: Invalid JSON, extra forbidden fields, duplicate `candidate_index`, boolean `top_k`/`candidate_index`, excessive `candidates` count (`> max_candidates`), or empty query/content.
  - `503 SERVICE_UNAVAILABLE`: Model not loaded/ready or concurrency queue saturated/timed out.
  - `500 INTERNAL_ERROR`: Unexpected inference or non-finite output error (sanitized message; never leaks raw text or stack traces).

---

## 6. Request / Response Data Flow

1. **Trusted Context Provided to RAG Capability:** Caller supplies verified `(query, org_id, authorized_tiers)`.
2. **Stage-1 Query Embedding (`src/rag/embeddings/`):** `EmbeddingPipeline.embed_query(query)` validates non-empty query and `<= 256` WordPiece tokens, producing a 384-d unit-normalized vector.
3. **Stage-1 Pre-Filtered Vector Search (`src/rag/storage/`):** `PgVectorStore.query_similar(query_vector, org_id=org_id, authorized_tiers=authorized_tiers, limit=candidate_k)` filters by `org_id` and `access_level = ANY(authorized_tiers)` in PostgreSQL (with RLS session context) before cosine distance ordering and `LIMIT candidate_k` (e.g., `20`).
4. **Authoritative Local Candidate Retention (`src/rag/reranking/`):**
   - `HttpRerankerClient` retains the exact authoritative `Sequence[KBArticleResult]` list (`candidates[0..N-1]`) in memory.
   - If `N == 0`: short-circuit and return empty results immediately (0 HTTP calls).
   - If `N == 1`: per approved **Decision B**, `skip_single_candidate=False` by default so single candidates are sent to the reranking service for consistent `rerank_score` and `rerank_ms` telemetry during evaluation (configurable for future optimization).
5. **Minimal Request Dispatch (`HttpRerankerClient` via `httpx`):**
   - Builds minimal payload: `{"query": query, "top_k": top_k, "candidates": [{"candidate_index": i, "content": c.content} for i, c in enumerate(candidates)]}`.
   - Sends `POST /v1/rerank` with configured `httpx.Timeout(connect=..., read=...)`, auth header, `X-Request-ID`, and bounded transient retry policy (`502/503/504`/transport errors only).
6. **Service Validation & Cross-Encoder Scoring (`services/reranking-service/`):**
   - Auth dependency verifies token via `hmac.compare_digest` (when required).
   - Pydantic v2 validates `RerankRequest` (`extra="forbid"`, unique `candidate_index`, size caps).
   - Synchronous threadpool worker (guarded by concurrency semaphore) scores `[(query, c.content) for c in candidates]` via `CrossEncoder.predict(...)` inside `torch.inference_mode()`, verifies `math.isfinite` on all scores, sorts by `(-rerank_score, candidate_index)`, slices `[:top_k]` if `top_k` is set, and returns `RerankResponse`.
7. **Client Integrity Verification & Authoritative Reconstruction (`src/rag/reranking/`):**
   - Client checks every invariant fail-closed (`RerankerResponseError` on any violation):
     - `expected_count = N if top_k is None else min(top_k, N)`
     - `len(response.results) == expected_count` and `response.returned_count == expected_count` and `response.candidate_count == N`.
     - Every item's `candidate_index` is an `int` (not `bool`), `0 <= candidate_index < N`, and no `candidate_index` is duplicated (`len(seen_indices) == len(response.results)`).
     - `rerank_rank` is sequential `1..expected_count` (or validated monotonically) and `rerank_score` is a finite `float` (`math.isfinite`).
   - Client reconstructs immutable `RerankedResult` objects **strictly from authoritative local `candidates[item.candidate_index]`**:
     - `document_id = orig.document_id`
     - `chunk_index = orig.chunk_index`
     - `chunk_id = orig.chunk_id`
     - `title = orig.title`
     - `content = orig.content`
     - `access_level = orig.access_level`
     - `retrieval_score = orig.similarity_score` *(Stage-1 cosine score preserved)*
     - `rerank_score = float(item.rerank_score)` *(stored separately)*
     - `original_rank = item.candidate_index + 1`
     - `rerank_rank = pos` (`1..expected_count`)
   - Because reconstruction reads exclusively from `candidates[item.candidate_index]`, the reranking service can never introduce, remove (beyond authorized `top_k` slicing), or modify candidate identities or metadata.

---

## 7. Integration with Existing Retrieval

### 7.1 Preserving M1–M6 Purity
- `EmbeddingPipeline` (`src/rag/embeddings/pipeline.py`), `PgVectorStore` (`src/rag/storage/store.py`), and `KBArticleResult` (`src/rag/storage/models.py`) remain **100% unmodified**.
- All 152 M6 storage tests and Contract v3.0 §5 serialization stay completely intact.

### 7.2 New RAG-Side Abstractions (`src/rag/reranking/`)
1. **`BaseRerankerClient` (ABC):**
   - `rerank(query: str, candidates: Sequence[KBArticleResult], *, top_k: Optional[int] = None) -> RerankBatchResult`
   - `health_check() -> bool`
2. **`MockRerankerClient(BaseRerankerClient)`:**
   - Offline deterministic test client (zero HTTP, zero model weights) implementing identical client-side validation/reconstruction semantics over deterministic scoring strategies (lexical overlap heuristic, reverse-order, or explicit score table) for Tier 1 unit tests.
3. **`HttpRerankerClient(BaseRerankerClient)`:**
   - Uses `httpx.Client` with connection pooling, explicit connect/read timeouts, bounded transient retries, optional bearer/internal-token auth, and fail-closed candidate-index verification + authoritative local reconstruction.
4. **`RerankingRetriever` (Composable Two-Stage Helper):**
   - Composes `(pipeline: QueryEmbeddingProtocol, store: RetrievalStoreProtocol, reranker: Optional[BaseRerankerClient] = None)`.
   - `retrieve(query, org_id, authorized_tiers, *, top_k=5, candidate_k=20) -> TwoStageRetrievalResult`
   - Exposes `embed_ms`, `db_ms`, `rerank_ms`, `total_ms`, `reranked: bool`, and `results: Tuple[RerankedResult, ...]`.
   - Note on `RerankedResult` compatibility with M7 metrics: `RerankedResult` provides a `similarity_score` property aliasing `retrieval_score` alongside `rerank_score`, `document_id`, `chunk_index`, `title`, `content`, and `access_level`, satisfying `RetrievedChunkProtocol` in `src/rag/evaluation/metrics.py` without altering `metrics.py` or overwriting cosine similarity with cross-encoder logits!

### 7.3 Future Orchestrator / Backend Integration Boundary (Outside M8)
- When integrated later, the Backend or LangGraph orchestrator invokes our RAG capability (`RerankingRetriever.retrieve(...)`) with verified `(org_id, authorized_tiers)` resolved by Backend auth (`/auth/me`).
- M8 delivers the clean `RerankingRetriever` interface and HTTP reranking service API without adding any Backend routes, MCP tools, or LangGraph nodes.

---

## 8. Dependencies and Configuration

### 8.1 Dependency Separation Decision (`httpx` Approved Direction)

| Location | Dependencies | Purpose & Why Kept Separate |
|---|---|---|
| **Root `requirements.txt`** *(RAG Core + Client Side)* | Keep existing M1–M7 deps (`sentence-transformers`, `transformers`, `torch`, `psycopg[binary]`, `psycopg-pool`, `pgvector`) and add **`httpx>=0.27.0,<0.29.0`** as the RAG-side HTTP client. | **`httpx` is selected** for its clean sync `httpx.Client` connection pooling, explicit separate `connect`/`read` timeouts, `MockTransport` testability, and alignment with FastAPI `TestClient`. **FastAPI, Uvicorn, Pydantic, and cross-encoder service code stay completely out of root `requirements.txt`** so the core RAG library remains decoupled from web-server frameworks and avoids dependency conflicts with Backend/MCP services (`docs/README.md` §2). |
| **`services/reranking-service/requirements.txt`** *(Independent Service)* | `fastapi>=0.115.0,<0.116.0`<br>`uvicorn[standard]>=0.32.0,<0.35.0`<br>`pydantic>=2.9.0,<3.0.0`<br>`sentence-transformers>=3.0.0,<3.4.0`<br>`transformers>=4.40.0,<4.48.0`<br>`torch>=2.2.0,<2.6.0` *(CPU wheel index in Dockerfile)*<br>`httpx>=0.27.0,<0.29.0` *(for FastAPI `TestClient`)* | **Service dependencies are isolated** in their own `requirements.txt` and container image. The service needs FastAPI/Uvicorn/ML inference libs and **must NOT include `psycopg`, `psycopg-pool`, or `pgvector`**—enforcing at the package level that it cannot connect to PostgreSQL. Both environments can be upgraded, scaled, and deployed independently. |

> **Strict Restriction:** No packages will be installed and no model weights will be downloaded until the M8 plan and specification are approved and the relevant implementation stage is authorized.

### 8.2 Configuration & Environment Variables

#### RAG-Side Client (`RerankerConfig.from_env()` in `src/rag/reranking/`)
- `RAG_RERANKER_ENABLED` (default: `true`)
- `RAG_RERANKER_BASE_URL` (default: `http://127.0.0.1:8001`)
- `RAG_RERANKER_API_KEY` (default: `""`; sent in `Authorization: Bearer <key>` / `X-Internal-Service-Token` when non-empty)
- `RAG_RERANKER_CONNECT_TIMEOUT_SECONDS` (default: `2.0`)
- `RAG_RERANKER_READ_TIMEOUT_SECONDS` (default: `10.0`)
- `RAG_RERANKER_MAX_RETRIES` (default: `1`, transient transport/`502`/`503`/`504` only)
- `RAG_RERANKER_CANDIDATE_K` (default: `20`)
- `RAG_RERANKER_FALLBACK_ON_ERROR` (default: `false` — strict fail-closed by default for tests/evaluation; opt-in `true` for resilient serving)

#### Reranking Service (`ServiceSettings.from_env()` in `services/reranking-service/`)
- `RERANKER_ENV` (default: `"production"` — allowed values `"production"` | `"development"`).
- `RERANKER_AUTH_REQUIRED` (default: `true` — **production must require authentication**).
  - **Fail-Closed Startup Rule:** If `RERANKER_AUTH_REQUIRED=true` and `RERANKER_API_KEY` is missing or whitespace-only, `ServiceSettings` / app startup **must raise a fatal configuration error and refuse to start**. There is **zero silent fallback** to unauthenticated mode.
  - **Explicit Local Dev Opt-Out:** Unauthenticated requests are permitted **only** when both `RERANKER_ENV=development` and `RERANKER_AUTH_REQUIRED=false` are explicitly configured; setting `RERANKER_AUTH_REQUIRED=false` under `RERANKER_ENV=production` is rejected at startup.
- `RERANKER_API_KEY` (shared internal service secret; placeholder comment only in `.env.example`, never committed).
- `RERANKER_HOST` (default: `127.0.0.1` locally; `0.0.0.0` inside Docker container with host port mapped strictly to `127.0.0.1:8001:8001`).
- `RERANKER_PORT` (default: `8001`).
- `RERANKER_MODEL_NAME` (default: `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- `RERANKER_DEVICE` (default: `cpu`).
- `RERANKER_MAX_LENGTH` (default: `512`).
- `RERANKER_BATCH_SIZE` (default: `32`).
- `RERANKER_LOCAL_FILES_ONLY` (default: `false` unless offline/baked; `true` in offline tests/HF offline mode).
- `RERANKER_MAX_CANDIDATES` (default: `50`).
- `RERANKER_MAX_QUERY_CHARS` (default: `4096`).
- `RERANKER_MAX_CONTENT_CHARS` (default: `16384`).
- `RERANKER_MAX_CONCURRENT_REQUESTS` (default: `2`).
- `RERANKER_LOG_LEVEL` (default: `INFO`).

### 8.3 Docker Packaging & Local Development
- `services/reranking-service/Dockerfile`:
  - Base image: `python:3.10-slim` (matching Python `3.10.12`).
  - Installs CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`) + `services/reranking-service/requirements.txt`.
  - Runs as non-root `appuser`.
  - Supports mounting local HuggingFace cache (`-v ~/.cache/huggingface:/home/appuser/.cache/huggingface:ro`) or optional build-arg model pre-fetch (`PREFETCH_MODEL=true/false`) for offline startup.
  - Exposes `8001`; Docker `HEALTHCHECK` queries `http://127.0.0.1:8001/health/live` via stdlib `urllib.request`.
- `services/reranking-service/docker-compose.yml`:
  - Binds strictly to `127.0.0.1:${RERANKER_PORT:-8001}:8001` (matching `M6-FU-01` hardening in `docker/docker-compose.rag-db.yml`).
  - Passes `RERANKER_ENV`, `RERANKER_AUTH_REQUIRED`, and `RERANKER_API_KEY` explicitly (requiring `RERANKER_API_KEY` when auth is enabled).

---

## 9. Security Considerations

1. **Zero Independent Retrieval or DB Access:**
   - The reranking service has zero PostgreSQL drivers (`psycopg`/`pgvector`), zero DSN variables, and zero filesystem access to `data/raw/`. It cannot query `knowledge_base_articles` or widen the candidate pool.
2. **Tenant Isolation & Authorization Enforcement (Pre-Reranking):**
   - `org_id` and `authorized_tiers` enforcement occurs 100% before reranking inside `PgVectorStore.query_similar()` (SQL `WHERE org_id = ... AND access_level = ANY(...)` + PostgreSQL RLS).
   - `org_id` and `access_level` are not even transmitted to the reranking service.
3. **Candidate Identity & Metadata Integrity:**
   - The reranker receives only `(candidate_index, content)` and returns only `(candidate_index, rerank_score, rerank_rank)`.
   - The RAG client validates response count, index bounds (`0 <= idx < N`), type (`int`, not `bool`), and uniqueness, rejecting unknown, duplicate, or invalid candidate indices fail-closed (`RerankerResponseError`).
   - Final `RerankedResult` objects are reconstructed exclusively from authoritative local `KBArticleResult` instances, preserving `document_id`, `chunk_index`, `chunk_id`, `title`, `content`, `access_level`, and `retrieval_score` untouched.
4. **Authentication Policy (Fail-Closed Production Default):**
   - Production requires service-to-service token auth (`RERANKER_AUTH_REQUIRED=true`, verified via `hmac.compare_digest`); missing `RERANKER_API_KEY` aborts startup with zero silent fallback.
   - Local unauthenticated mode requires explicit opt-in (`RERANKER_ENV=development` AND `RERANKER_AUTH_REQUIRED=false`).
   - `/health/live` and `/health/ready` remain unauthenticated for orchestrator probes, expose zero sensitive payloads, and should be restricted to internal/loopback networks in deployment.
5. **Sensitive Content & Untrusted Input Protection:**
   - `query` and `content` may contain `internal_staff`/`admin_only` text or embedded prompt-injection text. Both client and service treat them strictly as untrusted data strings for tokenization/scoring and **never** log `query`, `content`, or tokens at any log level or inside error envelopes.
   - Payload caps (`max_candidates=50`, `max_query_chars=4096`, `max_content_chars=16384`) and inference semaphore (`max_concurrent_requests=2`) mitigate CPU/memory DoS.

---

## 10. Testing Strategy

Following the repository's **two-tier testing pattern** (`tests/test_m5_real_inference.py`, `tests/test_m6_storage.py`, `tests/test_m7_evaluation.py`):

### 10.1 Independent Service Tests (`services/reranking-service/tests/`)
- **Tier 1 (Offline Unit & FastAPI `TestClient` Tests — Zero Model Download):**
  - Uses an injected deterministic `CrossEncoder` stub via FastAPI `app.state`.
  - Tests `GET /health/live` (`200`), `GET /health/ready` (`503` before load, `200` after load).
  - Tests `POST /v1/rerank`: ordering correctness, deterministic tie-breaking `(-rerank_score, candidate_index)`, `top_k` slicing / `top_k=None` / `top_k > len(candidates)` clamping, empty `candidates=[]` handling.
  - Tests strict validation rejections (`422` Contract §3 error envelope): extra unknown fields rejected (`extra="forbid"` — e.g., passing `metadata` or `access_level` fails `422`), empty query, duplicate `candidate_index`, negative/bool `candidate_index`/`top_k`, exceeding `max_candidates`.
  - Tests authentication fail-closed behavior: startup fails when `RERANKER_AUTH_REQUIRED=true` and `RERANKER_API_KEY` is empty; startup fails when `RERANKER_ENV=production` and `RERANKER_AUTH_REQUIRED=false`; `401 UNAUTHORIZED` on missing/invalid token; explicit dev opt-out works only when both `RERANKER_ENV=development` and `RERANKER_AUTH_REQUIRED=false`.
  - Tests logging privacy (`caplog`): asserts raw query text, chunk content, and API key never appear in logs or HTTP error responses.
- **Tier 2 (Live Cross-Encoder Model Tests — `@pytest.mark.skipif` if weights/deps unavailable):**
  - Loads cached `cross-encoder/ms-marco-MiniLM-L-6-v2` (`local_files_only=True`), verifies semantic preference over boilerplate `Purpose`/`Scope` text, finite logits, and `/health/ready` `200 OK`.

### 10.2 RAG Client & Integration Tests (`tests/test_m8_reranking.py`)
- **Tier 1 (Offline Unit Tests — Zero Network, Zero DB, Zero Model Weights):**
  - `RerankerConfig` validation (invalid URLs, non-positive timeouts, negative retries, `bool` rejection).
  - `HttpRerankerClient` tested against `httpx.MockTransport`: verifies minimal request payload (`{query, top_k, candidates: [{candidate_index, content}]}` with zero `access_level`/metadata sent), auth header propagation, connect/read timeouts, transient `503` retries, non-retry on `422`/`401`.
  - **Candidate Identity & Integrity Boundary Tests (Critical):**
    - Rejects unknown/out-of-range `candidate_index` (e.g., `-1` or `>= N`).
    - Rejects duplicate `candidate_index` in response.
    - Rejects wrong `returned_count` / missing items (`len(results) != expected_count`).
    - Rejects `bool` `candidate_index` or non-finite (`NaN`/`Inf`) `rerank_score`.
    - Verifies authoritative local `KBArticleResult` fields (`document_id`, `chunk_index`, `chunk_id`, `title`, `content`, `access_level`, `similarity_score`) are preserved intact while `rerank_score` is stored separately.
  - Verifies strict fail-closed (`fallback_on_error=False` raises `RerankerError`) vs. configurable fallback (`fallback_on_error=True` returns Stage-1 order with `reranked=False`).
  - `RerankingRetriever` offline tests with `DeterministicMockEmbeddingClient` + mock store + `MockRerankerClient`, plus evaluation integrity tests verifying candidate-set invariance (`set_before == set_after`).
  - Logging privacy verification (`caplog`).
- **Tier 2 (Live End-to-End Integration Tests — Skipped cleanly if DB/Service/Weights Unavailable):**
  - Targets live reranking service + `rag_pgvector_db` (`127.0.0.1:5434`).
  - Runs M7 Security Mode A (`15/15` cases) **with reranking enabled** and asserts `0` cross-tenant leaks, `0` unauthorized-tier leaks, `0` forbidden-doc leaks, and `0` validation bypasses.
  - Runs adversarial check confirming reranking never surfaces `admin_only` or foreign-tenant chunks excluded by Stage 1.

---

## 11. M7 Baseline Comparison Strategy

Milestone M7 (`eval/datasets/kb_eval_v1.json`, `eval/reports/m7_baseline/`) is our **frozen empirical baseline** and MUST NOT be modified.

### 11.1 Two Evaluation Modes (Controlled Apples-to-Apples Comparison)

To avoid ambiguity with M7's read-only vs. stateful security probes ("M7 Security Mode A / Mode B"), M8 defines two explicit quality evaluation modes:

#### Evaluation Mode A — Original Retrieval Without Reranking (Baseline)
```text
Query
  |
Embedding (all-MiniLM-L6-v2)
  |
PgVectorStore (limit=20, SQL pre-filtered)
  |
Original ranking (cosine similarity descending)
  |
M7 metrics (K = 1, 3, 5, 10, 20)
```

#### Evaluation Mode B — Retrieval Followed by Reranking
```text
Query
  |
Embedding (all-MiniLM-L6-v2)
  |
PgVectorStore (candidate_k=20, SQL pre-filtered)
  |
Candidate chunks (up to 20 authorized chunks)
  |
Reranking service (POST /v1/rerank, top_k=None)
  |
Reranked candidates (20 candidates reordered by rerank_score)
  |
M7 metrics (K = 1, 3, 5, 10, 20)
```

**Controlled Experiment Constants:** Both Mode A and Mode B use the exact same:
- M7 evaluation dataset (`eval/datasets/kb_eval_v1.json`, `28` quality + `15` security cases),
- Corpus (`data/raw/`, `10` documents / `113` chunks in `localhost:5434/rag_storage_db`),
- Embedding model (`sentence-transformers/all-MiniLM-L6-v2`, 384-d),
- Retrieval configuration (`PgVectorStore.query_similar` exact cosine scan),
- Initial candidate count (`candidate_k = 20`).

*(Latency telemetry is measured in a separate timed pass at production-representative `candidate_k=20, top_k=5` across 3 warm rounds after warmup, recording `embed_ms`, `db_ms`, `rerank_ms`, and `total_ms`.)*

### 11.2 Evaluation Integrity Requirements (Coverage vs. Ranking Quality)

Reranking changes **candidate ordering**, NOT **candidate membership**. Evaluation must strictly separate:
1. **Candidate-Set Coverage (Stage-1 Retrieval Responsibility):** Determined by `PgVectorStore` + `candidate_k=20`.
2. **Ranking Quality (Stage-2 Reranking Responsibility):** Determined by `POST /v1/rerank` ordering within those `20` candidates.

**Mandatory Integrity Verification in M8 Evaluation:**
- Compare the exact set of `(document_id, chunk_index)` (and `chunk_id` when present) before and after reranking for every query.
- Assert `before_candidate_set == after_candidate_set` when `top_k=None` (all `20` candidates reranked without dropping or adding).
- Assert that **`Hit Rate@20` and `Recall@20` in Evaluation Mode B equal Evaluation Mode A (`0.9643`)**.
- **Failure Rule:** If `HR@20`, `Recall@20`, or candidate ID sets differ between Mode A and Mode B under `candidate_k=20, top_k=None`, treat it as a hard integrity defect (candidate loss, duplication, or evaluation bug) and fail/investigate immediately.

### 11.3 Metric Priorities & Comparison Artifacts
- **Primary Metrics:** `MRR@5` / `MRR@10`, `nDCG@5` / `nDCG@10`, `HR@1`, `HR@5`, and `Recall@5`.
- **Secondary Metrics:** `Precision@1`, `@3`, `@5` (interpreted alongside `mean |G|`).
- **Integrity Invariant:** `HR@20` and `Recall@20` equality (`0.9643`) + candidate-set equality.
- **Comparison Outputs:** Write Mode B artifacts to a separate directory (`eval/reports/m8_reranked/`), preserve `eval/reports/m7_baseline/` untouched, report metric deltas ($\Delta$) and rank transitions across the `12` M7 flagged cases (e.g., `EVAL-ORGA-004`, `EVAL-ORGA-011`, `EVAL-ORGB-001`, `EVAL-ORGB-004`, `EVAL-ORGB-008`, `EVAL-ORGB-012`, noting `EVAL-ORGB-011` as a Stage-1 top-20 miss boundary), and document findings in `docs/experiments/08-reranking-evaluation.md`.

---

## 12. Proposed Directory Structure

```text
.
├── requirements.txt                         # Add httpx>=0.27.0,<0.29.0 (RAG client only; no FastAPI/service deps)
├── .env.example                             # Add RAG_RERANKER_* & RERANKER_* non-secret defaults
├── src/
│   └── rag/
│       ├── chunking/                        # M3 (UNTOUCHED)
│       ├── embeddings/                      # M4–M5 (UNTOUCHED)
│       ├── storage/                         # M6 (UNTOUCHED)
│       ├── reranking/                       # NEW: M8 RAG-Side Client & Composable Retriever
│       │   ├── __init__.py
│       │   ├── exceptions.py                # RerankerError, ConfigError, ConnectionError, TimeoutError, ResponseError
│       │   ├── models.py                    # RerankerConfig, RerankItemScore, RerankedResult, RerankBatchResult, TwoStageRetrievalResult
│       │   ├── client.py                    # BaseRerankerClient, MockRerankerClient, HttpRerankerClient (httpx)
│       │   └── retriever.py                 # RerankingRetriever (composes embed_query + PgVectorStore + BaseRerankerClient)
│       └── evaluation/                      # M7 Extended cleanly for Mode A/B reranking + candidate-set integrity
│           ├── models.py                    # Optional reranker metadata / stage latency field (rerank_ms)
│           ├── runner.py                    # Optional reranker injection, candidate_k, candidate-set invariance check
│           ├── reporter.py                  # Optional baseline-vs-reranked delta table & rerank_ms serialization
│           └── cli.py                       # Optional --reranker-url / --candidate-k / --compare-baseline flags
├── services/
│   └── reranking-service/                   # NEW: M8 Independently Deployable FastAPI Service
│       ├── README.md                        # Service API, auth policy, env vars, local run, Docker instructions
│       ├── requirements.txt                 # FastAPI, Uvicorn, Pydantic, sentence-transformers, torch-cpu, httpx
│       ├── Dockerfile                       # Slim Python 3.10 CPU container, non-root user, healthcheck
│       ├── docker-compose.yml               # Standalone local service container (127.0.0.1:8001:8001)
│       ├── app/
│       │   ├── __init__.py
│       │   ├── config.py                    # ServiceSettings (secure-by-default auth, fail-closed checks)
│       │   ├── errors.py                    # Contract §3 error envelope handlers
│       │   ├── auth.py                      # Constant-time internal service token guard
│       │   ├── schemas.py                   # Strict Pydantic v2 RerankRequest (extra="forbid"), RerankResponse, HealthResponse
│       │   ├── model.py                     # CrossEncoderManager (lifespan load/unload, readiness, torch.inference_mode)
│       │   └── main.py                      # FastAPI app, lifespan, /health/live, /health/ready, /v1/rerank
│       └── tests/
│           ├── __init__.py
│           ├── test_service_api.py          # Tier 1 FastAPI TestClient tests (mocked model, auth, privacy)
│           └── test_service_model.py        # Tier 2 live CrossEncoder tests (skip if offline/weights absent)
├── tests/
│   ├── test_m7_evaluation.py                # Existing 47 tests must stay 100% passing
│   └── test_m8_reranking.py                 # NEW: Client, integrity, RerankingRetriever, & M8 eval tests
└── docs/
    ├── plans/
    │   └── 08-reranking-service-plan.md     # This plan (uncommitted until approved/instructed)
    ├── specs/
    │   └── SPEC-08-reranking-service.md     # Created ONLY after formal plan approval
    ├── design/
    │   └── 08-reranking-service.md          # Created on implementation completion
    └── experiments/
        └── 08-reranking-evaluation.md       # Created ONLY after live Mode A vs Mode B evaluation run
```

---

## 13. Files to Create and Modify (Upon Approval)

### Files to Create
- `src/rag/reranking/__init__.py`, `exceptions.py`, `models.py`, `client.py`, `retriever.py`
- `services/reranking-service/README.md`, `requirements.txt`, `Dockerfile`, `docker-compose.yml`
- `services/reranking-service/app/__init__.py`, `config.py`, `errors.py`, `auth.py`, `schemas.py`, `model.py`, `main.py`
- `services/reranking-service/tests/__init__.py`, `test_service_api.py`, `test_service_model.py`
- `tests/test_m8_reranking.py`
- Documentation after plan/spec approval and implementation: `docs/specs/SPEC-08-reranking-service.md`, `docs/design/08-reranking-service.md`, `docs/experiments/08-reranking-evaluation.md`.

### Files to Modify (Minimal, Backward-Compatible Only)
- `requirements.txt` (root): Add `httpx>=0.27.0,<0.29.0` upon Stage 0/Stage 3 dependency approval.
- `.env.example`: Document `RAG_RERANKER_*` and `RERANKER_*` non-secret defaults.
- `src/rag/evaluation/models.py`, `runner.py`, `reporter.py`, `cli.py`: Add backward-compatible optional `reranker` support (`reranker=None` preserves 100% identical M7 behavior), candidate-set preservation verification, `rerank_ms` latency tracking, and Mode A vs. Mode B comparison reporting.
- `docs/README.md`, `docs/ARCHITECTURE.md`, `docs/STATUS.md`, `docs/CHANGELOG.md`: Updated only at Stage 6 closeout.

### Files Explicitly Untouched
- `src/rag/chunking/*`, `src/rag/embeddings/*`, `src/rag/storage/*`
- `docker/docker-compose.rag-db.yml`, `docker/init-rag-db.sql`
- `eval/datasets/kb_eval_v1.json` and `eval/reports/m7_baseline/*`
- `docs/CONTRACTS.md`

---

## 14. Risks and Mitigations

| Risk | Likelihood / Impact | Mitigation |
|---|---|---|
| **Cross-encoder CPU latency spike** (`rerank_ms` too high for 20 candidates) | Medium / Medium | Benchmark `ms-marco-MiniLM-L-6-v2` on 20 candidates in Stage 4; support configurable `candidate_k` (`10` vs `20`), `batch_size`, and `torch.set_num_threads`. |
| **FastAPI event-loop blocking during PyTorch inference** | High if `async def` used / High | Implement `/v1/rerank` as synchronous `def` (AnyIO worker threadpool) + bounded `Semaphore` so `/health/live` never stalls. |
| **Silent unauthenticated service exposure in production** | Medium / Critical | Default `RERANKER_ENV=production` and `RERANKER_AUTH_REQUIRED=true`; refuse startup if secret is empty; allow unauthenticated requests only on explicit `RERANKER_ENV=development` + `RERANKER_AUTH_REQUIRED=false`. |
| **Offline / Docker startup failure downloading HuggingFace weights** | Medium / High | Support `RERANKER_LOCAL_FILES_ONLY` + HF cache mount or optional Docker build-arg pre-fetch; `/health/ready` fails closed (`503`) until model is loaded. |
| **Candidate tampering, duplication, or dropped candidates** | Low / Critical | Send only `(candidate_index, content)`; verify expected count, index bounds `[0..N-1]`, and uniqueness; reconstruct final results strictly from local `KBArticleResult` objects; verify Mode A vs Mode B candidate-set equality (`HR@20`/`Recall@20` invariant). |
| **Sensitive chunk/query leakage into logs or HTTP errors** | Medium / Critical | Central error envelope strips raw inputs; structured logger logs only `request_id`, counts, timings, and status codes; unit tests assert zero leakage via `caplog`. |
| **Score confusion between cosine similarity and raw MS MARCO logits** | Medium / Medium | Preserve `retrieval_score` (cosine) and `rerank_score` (logit) as distinct fields; never overwrite cosine similarity with negative logits. |
| **M7 regression or baseline contamination** | Low / High | Keep `reranker=None` as default across `RetrievalEvaluator`, never touch `eval/reports/m7_baseline/`, and assert all `278` M1–M7 tests remain green. |

---

## 15. Milestone Acceptance Criteria

1. **Clear Service Separation:** `services/reranking-service/` runs as an independent FastAPI process/container with zero imports from `src/rag/`, zero DB drivers, and zero database dependencies; `src/rag/reranking/` uses `httpx` to communicate exclusively over HTTP (or `MockRerankerClient` in offline tests).
2. **Candidate & Metadata Integrity:** Service receives only `(query, top_k, [{candidate_index, content}])`; client verifies candidate count, index bounds, and uniqueness, rejects unknown/duplicate/invalid indices fail-closed, and reconstructs final results strictly from authoritative local `KBArticleResult` objects with `retrieval_score` and `rerank_score` separated.
3. **Fail-Closed Auth Policy:** Production mode requires internal token auth and refuses startup if secret is missing (no silent fallback); explicit local dev unauthenticated mode is tested separately.
4. **Zero Security Regressions:** All `15/15` M7 Security Mode A checks and Mode B isolation guarantees pass with reranking enabled (`0` cross-tenant leaks, `0` unauthorized-tier leaks, `0` validation bypasses); zero query/chunk text or secrets in logs.
5. **Empirical Mode A vs. Mode B Evaluation & Integrity:** `eval/datasets/kb_eval_v1.json` runs under Mode A (baseline) and Mode B (reranked, `candidate_k=20, top_k=None`), verifies candidate-set equality and `HR@20`/`Recall@20` invariance (`0.9643`), measures `embed_ms`/`db_ms`/`rerank_ms`/`total_ms`, and records findings in `docs/experiments/08-reranking-evaluation.md`.
6. **All Test Suites Green:** Existing `278` M1–M7 tests pass unmodified; all new tests in `tests/test_m8_reranking.py` and `services/reranking-service/tests/` pass.
7. **Clean Docker Packaging:** `services/reranking-service/Dockerfile` builds cleanly, `/health/live` and `/health/ready` work as specified, and host binding defaults to `127.0.0.1:8001`.

---

## 16. Ordered Implementation Stages (Post-Approval)

Every stage below is independently testable, gated on prior stage completion, and **must not proceed into the next stage without human review and explicit approval**.

### Stage 0 — Formal Specification & Dependency Approval
- **Objective:** Translate the approved M8 plan into `docs/specs/SPEC-08-reranking-service.md` locking exact Pydantic/dataclass schemas, error codes, auth startup rules, `httpx` dependency approval, and evaluation invariants.
- **Dependencies:** Formal human approval of `docs/plans/08-reranking-service-plan.md`.
- **Files Created / Modified:** Create `docs/specs/SPEC-08-reranking-service.md`.
- **Tests / Verification:** Specification completeness & alignment audit against `CONTRACTS.md` §3/§5 and M7 evaluation contracts.
- **Acceptance Criteria:** `SPEC-08` unambiguously specifies all interfaces, schemas, env vars, error responses, and test cases; dependency installation (`httpx` in root, service deps in isolated venv/container) explicitly approved.
- **Approval Gate:** Stop for `SPEC-08` review and explicit approval before writing any code or installing packages.

### Stage 1 — RAG-Side Reranking Abstractions, Models & Mock Client (`src/rag/reranking/`)
- **Objective:** Implement core exceptions, `RerankerConfig`, immutable result models (`RerankedResult`, `RerankBatchResult`), `BaseRerankerClient`, and offline `MockRerankerClient`.
- **Dependencies:** Stage 0 (`SPEC-08` approved).
- **Files Created / Modified:** Create `src/rag/reranking/__init__.py`, `exceptions.py`, `models.py`, `client.py` (base + mock), and initial unit tests in `tests/test_m8_reranking.py`.
- **Tests (Independent):** Tier 1 offline unit tests for config validation (URLs, timeouts, `bool` rejection), `RerankedResult` field invariants (`retrieval_score` vs `rerank_score`), `MockRerankerClient` deterministic scoring, and candidate-index integrity checks.
- **Acceptance Criteria:** All Stage 1 unit tests pass offline with zero network/DB/model calls; existing `278` M1–M7 tests remain green.
- **Approval Gate:** Review Stage 1 results and obtain explicit approval before Stage 2.

### Stage 2 — Independent FastAPI Reranking Service Core & Tier 1 Tests (`services/reranking-service/`)
- **Objective:** Implement the standalone FastAPI application (`config.py`, `errors.py`, `auth.py`, `schemas.py`, `model.py`, `main.py`) with mocked/injectable model support and strict auth/validation enforcement.
- **Dependencies:** Stage 0 (`SPEC-08` approved); service dependency installation approved.
- **Files Created / Modified:** Create `services/reranking-service/requirements.txt`, `services/reranking-service/app/{__init__.py,config.py,errors.py,auth.py,schemas.py,model.py,main.py}`, and `services/reranking-service/tests/{__init__.py,test_service_api.py}`.
- **Tests (Independent):** Tier 1 FastAPI `TestClient` tests with stubbed model verifying `/health/live`, `/health/ready` (`503` vs `200`), `/v1/rerank` sorting & tie-breaking, `extra="forbid"` rejection of arbitrary metadata (`422`), auth startup failure on missing secret, `401` on invalid token, explicit dev opt-out, concurrency guard, and `caplog` privacy (zero raw text/tokens logged).
- **Acceptance Criteria:** 100% of `test_service_api.py` passes offline without model downloads; zero imports from `src/rag/` or DB drivers.
- **Approval Gate:** Review Stage 2 results and obtain explicit approval before Stage 3.

### Stage 3 — RAG `httpx` Client & Two-Stage `RerankingRetriever`
- **Objective:** Implement `HttpRerankerClient` (using `httpx`) with timeouts, transient retries, fail-closed candidate-index verification, authoritative local `KBArticleResult` reconstruction, and `RerankingRetriever`.
- **Dependencies:** Stage 1 (`src/rag/reranking/` models/base) and Stage 2 (locked `/v1/rerank` HTTP schema); root `httpx` install approved.
- **Files Created / Modified:** Update `requirements.txt` (add `httpx`), `.env.example`, `src/rag/reranking/client.py` (`HttpRerankerClient`), `src/rag/reranking/__init__.py`; create `src/rag/reranking/retriever.py`; extend `tests/test_m8_reranking.py`.
- **Tests (Independent):** Tier 1 offline tests via `httpx.MockTransport` covering minimal payload enforcement, auth header forwarding, connect/read timeouts, transient `503` retries, non-retry on `401`/`422`, tampered response rejection (unknown/duplicate/bool/out-of-range `candidate_index`, wrong count, non-finite score), fallback vs. strict mode, `RerankingRetriever` with `DeterministicMockEmbeddingClient` + mock store, and `caplog` privacy.
- **Acceptance Criteria:** All Stage 3 unit and integrity boundary tests pass offline; `278` M1–M7 tests remain green.
- **Approval Gate:** Review Stage 3 results and obtain explicit approval before Stage 4.

### Stage 4 — Real Cross-Encoder Model Integration & Docker Packaging
- **Objective:** Wire real `cross-encoder/ms-marco-MiniLM-L-6-v2` inference into `CrossEncoderManager` (`torch.inference_mode()` on CPU, `local_files_only` support), verify live service behavior, and package Docker container + Compose.
- **Dependencies:** Stage 2 (`services/reranking-service/app/`) and Stage 3 (`HttpRerankerClient`); approval to cache `ms-marco-MiniLM-L-6-v2` weights.
- **Files Created / Modified:** Update `services/reranking-service/app/model.py` (if needed), create `services/reranking-service/tests/test_service_model.py`, `services/reranking-service/Dockerfile`, `services/reranking-service/docker-compose.yml`, `services/reranking-service/README.md`.
- **Tests (Independent):** Tier 2 live `CrossEncoder` tests (`skipif` offline/no weights) confirming semantic preference over boilerplate `Purpose`/`Scope` chunks and finite logits; live HTTP smoke test against running container verifying `/health/live`, `/health/ready`, auth enforcement, and `/v1/rerank` latency on 20 candidates.
- **Acceptance Criteria:** Container builds cleanly, starts as non-root user on `127.0.0.1:8001`, passes health probes, and `test_service_model.py` passes cleanly.
- **Approval Gate:** Review Stage 4 model & container test results and obtain explicit approval before Stage 5.

### Stage 5 — M7 Evaluation Integration & Mode A vs. Mode B Comparison Run
- **Objective:** Integrate optional reranking cleanly into `src/rag/evaluation/`, run controlled Mode A (baseline) vs. Mode B (reranked) evaluation on `eval/datasets/kb_eval_v1.json`, verify candidate-set preservation and security invariants, and record empirical findings.
- **Dependencies:** Stage 3 (`RerankingRetriever` / `HttpRerankerClient`) and Stage 4 (live reranking service).
- **Files Created / Modified:** Modify `src/rag/evaluation/{models.py,runner.py,reporter.py,cli.py}`; extend `tests/test_m8_reranking.py` (offline eval + live Mode A/B quality & security probes); create `docs/experiments/08-reranking-evaluation.md` (and `eval/reports/m8_reranked/` outputs).
- **Tests (Independent):** Offline tests verifying `reranker=None` preserves exact M7 behavior and candidate-set mismatch triggers hard failure; live evaluation run verifying `15/15` M7 Security Mode A checks (`0` leaks), `HR@20`/`Recall@20` invariance (`0.9643`), candidate-set equality (`before == after`), and 3-round latency breakdown (`embed_ms`, `db_ms`, `rerank_ms`, `total_ms`).
- **Acceptance Criteria:** Zero M7 test regressions (`47/47` M7 tests pass), zero security leaks, candidate-set invariance verified on `28/28` queries, and Mode A vs. Mode B comparison report documented without touching `eval/datasets/kb_eval_v1.json` or `eval/reports/m7_baseline/`.
- **Approval Gate:** Review Stage 5 empirical results and obtain explicit approval before Stage 6.

### Stage 6 — Documentation Closeout & Full Regression Verification
- **Objective:** Complete subsystem architecture documentation, update project status/navigation docs, run the entire repository and service test suites, and perform final senior-review diff audit.
- **Dependencies:** Stage 5 completed and approved.
- **Files Created / Modified:** Create `docs/design/08-reranking-service.md`; update `docs/README.md`, `docs/ARCHITECTURE.md`, `docs/STATUS.md`, `docs/CHANGELOG.md`.
- **Tests (Independent):** Run full root suite (`.venv/bin/python3 -m pytest -q`), full service suite (`pytest` under `services/reranking-service/`), and `--validate-only` CLI check; verify clean `git diff` with zero unintended edits or leaked secrets.
- **Acceptance Criteria:** 100% pass across all M1–M8 root and service test suites, all documentation links verified, and completion report delivered.
- **Approval Gate:** Final milestone review before any user-authorized Git commit/merge.

---

## 17. Approved Decisions (Resolution of Plan Review Questions)

The following decisions were explicitly approved during plan review and are finalized for `SPEC-08`:

1. **Decision A — Reranker Failure Behavior (`RAG_RERANKER_FALLBACK_ON_ERROR=false`):**
   - Strict fail-closed mode is the default (`fallback_on_error=False`).
   - If the reranking service fails, times out, or returns an invalid response, the RAG client raises a typed `RerankerError`.
   - Optional fallback mode (`fallback_on_error=True`) may return original Stage-1 retrieval results with `reranked=False` for explicit production resilience use cases.
   - Evaluation MUST use strict mode by default so service failures are never silently hidden.
2. **Decision B — Single-Candidate Behavior (`skip_single_candidate=false`):**
   - By default (`skip_single_candidate=False`), a single candidate (`N == 1`) is sent to the reranking service rather than bypassed.
   - This maintains uniform `rerank_score` presence and `rerank_ms` latency telemetry during evaluation; the flag remains configurable for future optimization.
   - Empty candidate lists (`N == 0`) continue to short-circuit locally with zero HTTP calls.
