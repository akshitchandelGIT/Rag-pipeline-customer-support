# Specification SPEC-08: Independent Reranking Service & RAG Client Integration

- **Milestone:** M8 — Independent Reranking Service & RAG Client Integration
- **Author:** Akshit Chandel (RAG & Knowledge Base Track)
- **Status:** Staged Specification — Aligned with Approved M8 Plan (Implementation Gated)
- **Governing Plan:** Approved Milestone M8 Plan ([08-reranking-service-plan.md](../plans/08-reranking-service-plan.md))
- **Governing Team Contract:** Shared Team Contract v3.0 Locked ([CONTRACTS.md](../CONTRACTS.md) §3 & §5)
- **Governing Architectural Decisions:** Decision D-001 (CLI-First), D-002 (Dataset-Driven), D-003 (Pre-Retrieval SQL Filtering), D-004 (UUID v4 Standardization)
- **Baseline Reference:** Milestone M7 Empirical Baseline ([07-baseline-retrieval-evaluation.md](../experiments/07-baseline-retrieval-evaluation.md), `eval/reports/m7_baseline/`)
- **Target RAG Client Package:** `src/rag/reranking/`
- **Target Independent Service:** `services/reranking-service/`
- **Target Test Suites:** `tests/test_m8_reranking.py`, `services/reranking-service/tests/`
- **Date:** 2026-12-05

---

## 1. Objective and Scope

### 1.1 Purpose
This technical specification defines the exact architecture, API contracts, data models, validation rules, security boundaries, failure-handling policies, cross-encoder inference lifecycle, dependency isolation, evaluation comparison protocol, and staged implementation gates for **Milestone M8: Reranking Service**.

Milestones M1–M7 established section-aware Markdown chunking (`src/rag/chunking/`), local CPU `all-MiniLM-L6-v2` 384-d embeddings (`src/rag/embeddings/`), PostgreSQL + `pgvector` SQL-prefiltered retrieval (`PgVectorStore` in `src/rag/storage/`), and a reproducible evaluation baseline (`src/rag/evaluation/`, `eval/reports/m7_baseline/`). While document-level retrieval in M7 achieved `HR@1 = 1.0000`, chunk-level retrieval achieved `HR@1 = 0.6071`, `HR@5 = 0.8571`, `Recall@5 = 0.7679`, `MRR@5 = 0.6976`, and `nDCG@5 = 0.6836` (`HR@20 = 0.9643`, `Recall@20 = 0.9643`) primarily because introductory boilerplate chunks (`Purpose`, `Scope`, `Introduction`) outranked specific policy/SOP subsections. Milestone M8 adds an independently deployable second-stage cross-encoder reranking service and a decoupled RAG-side HTTP client to reorder Stage-1 retrieved candidates without weakening tenant isolation or altering M1–M6 production retrieval storage.

### 1.2 In-Scope (Current M8 Deliverables)
1. **RAG-Side Reranking Client Package (`src/rag/reranking/`):**
   - Custom exception hierarchy (`exceptions.py`).
   - Immutable configuration and data models (`models.py`: `RerankerConfig`, `RerankCandidateScore`, `RerankedResult`, `RerankBatchResult`, `TwoStageRetrievalResult`).
   - Abstract client contract (`BaseRerankerClient`), offline deterministic test client (`MockRerankerClient`), and `httpx`-based HTTP client (`HttpRerankerClient`) enforcing minimal payload dispatch and authoritative local result reconstruction (`client.py`).
   - Composable two-stage retrieval helper (`RerankingRetriever` in `retriever.py`) orchestrating `EmbeddingPipeline`, `PgVectorStore`, and `BaseRerankerClient`.
2. **Independent FastAPI Reranking Microservice (`services/reranking-service/`):**
   - Standalone FastAPI application (`app/main.py`) with `POST /v1/rerank`, `GET /health/live`, and `GET /health/ready`.
   - Startup/shutdown model lifecycle via FastAPI `lifespan` (`app/model.py`), CPU/GPU `CrossEncoder` inference (`cross-encoder/ms-marco-MiniLM-L-6-v2` default), bounded concurrency, Contract §3 error envelopes (`app/errors.py`), fail-closed service-to-service authentication (`app/auth.py`), strict Pydantic v2 schemas (`app/schemas.py`), and environment settings (`app/config.py`).
   - Standalone `requirements.txt`, `Dockerfile`, `docker-compose.yml`, `README.md`, and service-specific tests (`services/reranking-service/tests/`).
3. **Evaluation Integration (`src/rag/evaluation/`):**
   - Backward-compatible optional reranker integration (`reranker=None` default) supporting Evaluation Mode A (baseline without reranking) vs. Evaluation Mode B (retrieval followed by reranking) on `eval/datasets/kb_eval_v1.json`, verifying candidate-set preservation and reporting latency/metric deltas.
4. **Two-Tier Automated Test Suites:**
   - Offline mocked unit/API/integrity tests (zero DB, zero network, zero model download) and live integration tests (`tests/test_m8_reranking.py` and `services/reranking-service/tests/`).

---

## 2. Explicit Non-Goals and Ownership Boundaries

### 2.1 Explicit Non-Goals
Milestone M8 **MUST NOT**:
- Connect the reranking service to PostgreSQL, bundle `psycopg`/`pgvector`, or configure any database DSNs inside `services/reranking-service/`.
- Allow the reranking service to read `data/raw/`, maintain a vector index, perform independent document retrieval, or introduce/fabricate candidates not present in the request.
- Modify `src/rag/chunking/`, `src/rag/embeddings/`, `src/rag/storage/` (`PgVectorStore`, `KBArticleResult`), `docker/docker-compose.rag-db.yml`, or `docker/init-rag-db.sql`.
- Modify M7 baseline artifacts (`eval/datasets/kb_eval_v1.json`, `eval/reports/m7_baseline/*`) or `docs/CONTRACTS.md`.
- Implement hybrid/BM25 sparse retrieval or HNSW/ANN vector indexing (deferred so M8 isolates pure Stage-2 reranking impact).
- Depend on future Backend HTTP API availability.

### 2.2 Agreed Ownership Boundary

| Track / Component | Owned Responsibilities | Outside M8 Scope |
|---|---|---|
| **RAG Capability (`src/rag/` + `services/reranking-service/`)** | Query embedding (`EmbeddingPipeline`), Stage-1 SQL-prefiltered retrieval (`PgVectorStore`), Stage-2 reranking HTTP client (`HttpRerankerClient`), independent reranking HTTP service (`services/reranking-service/`), authoritative ranked chunk reconstruction (`RerankingRetriever`), and RAG quality/security evaluation (`src/rag/evaluation/`). | User JWT decoding, `/auth/me` role/tier resolution, Backend REST API routes, MCP server tools/adapters, and LangGraph agent nodes/state. |
| **LangGraph Orchestrator (External Caller)** | Invokes the RAG capability with verified caller context (`org_id`, `authorized_tiers`) and consumes returned ranked chunks. | **No LangGraph code or dependency may be added in M8.** |
| **MCP Tools & Backend Services (External Tracks)** | Exposed MCP tool wrappers, `/auth/me` RBAC, and Backend HTTP orchestration. | **No MCP-specific code or dependency may be added in M8.** Future Backend API integration is documented as an external consumer only. |

---

## 3. Architecture and Component Responsibilities

```text
External Caller (Evaluation CLI / Future LangGraph Orchestrator via RAG Capability)
  │  verified context: (query: str, org_id: str, authorized_tiers: Sequence[str])
  ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ TRUSTED RAG CAPABILITY (In-Process: src/rag/)                                │
│                                                                              │
│  1. EmbeddingPipeline.embed_query(query) ──▶ 384-d L2 vector (MiniLM-L6-v2)  │
│  2. PgVectorStore.query_similar(..., limit=candidate_k)                      │
│     SQL: WHERE org_id = $1 AND access_level = ANY($2) ORDER BY <=> LIMIT $3  │
│     ──▶ Authoritative List[KBArticleResult] (N <= candidate_k, e.g. 20)      │
│  3. RerankingRetriever / HttpRerankerClient (src/rag/reranking/)             │
│     - Retains authoritative KBArticleResult[0..N-1] locally                  │
│     - Sends ONLY {query, top_k, candidates: [{candidate_index, content}]}    │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ HTTP POST /v1/rerank (127.0.0.1:8001)
                                     │ Headers: X-Request-ID, Authorization/Token
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ INDEPENDENT RERANKING MICROSERVICE (Separate Process/Container)              │
│ services/reranking-service/app/                                              │
│                                                                              │
│  - Internal Token Auth (hmac.compare_digest; fail-closed if prod secret unset)│
│  - Pydantic v2 Strict Validation (extra="forbid", caps, unique index)        │
│  - Sync Threadpool + Semaphore ──▶ CrossEncoder.predict(pairs)               │
│  - Deterministic sort: (-rerank_score, candidate_index), slice [:top_k]      │
│  - Returns ONLY {request_id, model_name, counts, inference_ms,               │
│                  results: [{candidate_index, rerank_score, rerank_rank}]}    │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ HTTP 200 JSON (or Contract §3 Error)
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ CLIENT VERIFICATION & AUTHORITATIVE RECONSTRUCTION (src/rag/reranking/)      │
│                                                                              │
│  - Validates result count, index type (int, non-bool), bounds [0..N-1],      │
│    uniqueness, monotonic rerank_rank, and finite rerank_score                │
│  - Rejects unknown, duplicate, or missing indices fail-closed                │
│  - Reconstructs RerankedResult[] from authoritative local KBArticleResult[i] │
│  - Preserves retrieval_score intact; stores rerank_score separately          │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Component Boundary Invariants
1. **Zero Cross-Imports:** `src/rag/reranking/` MUST NOT import any module from `services/reranking-service/`, and `services/reranking-service/` MUST NOT import `src/rag/`. All communication crosses HTTP/JSON (or `BaseRerankerClient` test doubles).
2. **Pre-Rerank Security Isolation (D-003):** `org_id` and `authorized_tiers` are enforced solely inside `PgVectorStore.query_similar()` before reranking. Neither `org_id` nor `access_level` is transmitted to the reranking service.
3. **Stateless Reranker:** The reranking service stores only loaded model weights in RAM—no database connections, no disk caching of queries/chunks, and no cross-request score caching.

---

## 4. RAG-Side Client Interfaces (`src/rag/reranking/`)

```text
src/rag/reranking/
├── __init__.py       # Public exports
├── exceptions.py     # RerankerError hierarchy
├── models.py         # RerankerConfig, RerankItemScore, RerankedResult, RerankBatchResult, TwoStageRetrievalResult
├── client.py         # BaseRerankerClient, MockRerankerClient, HttpRerankerClient
└── retriever.py      # RerankingRetriever
```

### 4.1 Exception Hierarchy (`exceptions.py`)
```python
class RerankerError(Exception):
    """Base exception for all RAG-side reranking errors."""

class RerankerConfigError(RerankerError):
    """Raised when RerankerConfig or environment configuration is invalid."""

class RerankerValidationError(RerankerError):
    """Raised when caller inputs (query, candidates, top_k) fail pre-flight validation."""

class RerankerConnectionError(RerankerError):
    """Raised when the reranking service is unreachable or returns 5xx after retries."""

class RerankerTimeoutError(RerankerError):
    """Raised when HTTP connect or read timeout is exceeded."""

class RerankerAuthError(RerankerError):
    """Raised on HTTP 401/403 authentication failure with the reranking service."""

class RerankerResponseError(RerankerError):
    """Raised when service payload fails schema, integrity, count, or index validation."""
```

### 4.2 Immutable Models & Configuration (`models.py`)

#### `RerankerConfig` (`@dataclass(frozen=True)`)
| Field | Type | Default | Validation Rule |
|---|---|---|---|
| `enabled` | `bool` | `True` | Must be `bool`. |
| `base_url` | `str` | `"http://127.0.0.1:8001"` | Non-empty `http://` or `https://` URL with hostname; trailing slash normalized. |
| `api_key` | `Optional[str]` | `None` | If provided, must be non-empty string when stripped; configured with `repr=False` (`field(default=None, repr=False)`) and excluded from `__str__`, logs, exceptions, and `run_metadata`. |
| `connect_timeout_seconds` | `float` | `2.0` | Finite numeric `> 0.0`, excluding `bool`. |
| `read_timeout_seconds` | `float` | `10.0` | Finite numeric `> 0.0`, excluding `bool`. |
| `max_retries` | `int` | `1` | `int >= 0` (excluding `bool`). |
| `retry_backoff_seconds` | `float` | `0.1` | Finite numeric `>= 0.0`, excluding `bool`. |
| `default_candidate_k` | `int` | `20` | `int >= 1` (excluding `bool`). |
| `fallback_on_error` | `bool` | `False` | **Decision A:** Must be `bool`; defaults strictly to `False`. |
| `skip_single_candidate` | `bool` | `False` | **Decision B:** Must be `bool`; defaults strictly to `False`. |

- Includes `@classmethod def from_env(cls) -> RerankerConfig` reading `RAG_RERANKER_*` variables (§11.1).

#### Wire-Response Item & Reconstructed Result Models
- **`RerankItemScore` (`@dataclass(frozen=True)`):** Internal representation of a validated service response item: `candidate_index: int`, `rerank_score: float`, `rerank_rank: int`.
- **`RerankedResult` (`@dataclass(frozen=True)`):** Authoritative reconstructed chunk result:
  - `document_id: str` (from local `KBArticleResult`)
  - `chunk_index: int` (from local `KBArticleResult`)
  - `title: str` (from local `KBArticleResult`)
  - `content: str` (from local `KBArticleResult`)
  - `access_level: str` (from local `KBArticleResult`)
  - `retrieval_score: float` (Stage-1 cosine similarity from `KBArticleResult.similarity_score`, **never overwritten**)
  - `rerank_score: Optional[float]` (raw cross-encoder logit; `None` only when not reranked, e.g., empty/bypassed/fallback)
  - `original_rank: int` (1-based Stage-1 rank)
  - `rerank_rank: int` (1-based final rank)
  - `chunk_id: Optional[str] = None` (from local `KBArticleResult`)
  - `@property def similarity_score(self) -> float`: returns `self.retrieval_score` (provides structural compatibility with `RetrievedChunkProtocol` in `src/rag/evaluation/metrics.py` without modifying `metrics.py` or confusing cosine score with logits).
  - `def to_contract_dict(self) -> dict`: emits Shared Team Contract v3.0 §5 `retrieve_kb` fields (`document_id`, `chunk_index`, `title`, `content`, `access_level`, `similarity_score` rounded to 4 decimals).
- **`RerankBatchResult` (`@dataclass(frozen=True)`):**
  - `results: Tuple[RerankedResult, ...]`
  - `reranked: bool` (`True` if scored by reranker, `False` if bypassed/fallback)
  - `model_name: Optional[str]`
  - `rerank_ms: float`
  - `request_id: Optional[str] = None`
  - `fallback_reason: Optional[str] = None` (safe error code/type only, never raw payloads)
- **`TwoStageRetrievalResult` (`@dataclass(frozen=True)`):**
  - `results: Tuple[RerankedResult, ...]`
  - `reranked: bool`
  - `candidate_count: int`
  - `embed_ms: float`
  - `db_ms: float`
  - `rerank_ms: float`
  - `total_ms: float`
  - `model_name: Optional[str] = None`
  - `request_id: Optional[str] = None`
  - `fallback_reason: Optional[str] = None`

### 4.3 Client Contract & Implementations (`client.py`)

```python
class BaseRerankerClient(ABC):
    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Score and reorder authoritative KBArticleResult candidates."""

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the reranker backend is ready, False otherwise."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the configured or active reranker model."""
```

1. **Shared Reconstruction Helper (`reconstruct_reranked_results`):**
   - Executed identically by both `HttpRerankerClient` and `MockRerankerClient` so all client invariants are enforced regardless of transport.
2. **`MockRerankerClient(BaseRerankerClient)`:**
   - Pure stdlib deterministic offline test double. Supports modes (`"token_overlap"`, `"reverse"`, `"identity"`, or explicit `score_fn` / score lookup) without network calls or model weights.
3. **`HttpRerankerClient(BaseRerankerClient)`:**
   - Uses `httpx.Client` (supports context manager `__enter__`/`__exit__`, `close()`, and injectable `transport: Optional[httpx.BaseTransport]` for Tier 1 `httpx.MockTransport` tests).
   - Validates `query` (non-empty string), `candidates` (sequence of `KBArticleResult`), and `top_k` (`None` or `int >= 1`, excluding `bool`).
   - Dispatches `POST {base_url}/v1/rerank` and `GET {base_url}/health/ready`.

### 4.4 Composable Two-Stage Retriever (`retriever.py`)
```python
class RerankingRetriever:
    def __init__(
        self,
        pipeline: QueryEmbeddingProtocol,
        store: RetrievalStoreProtocol,
        reranker: Optional[BaseRerankerClient] = None,
        *,
        default_candidate_k: int = 20,
    ) -> None: ...

    def retrieve(
        self,
        query: str,
        org_id: str,
        authorized_tiers: Sequence[str],
        *,
        top_k: int = 5,
        candidate_k: Optional[int] = None,
    ) -> TwoStageRetrievalResult: ...
```
- Enforces `candidate_k >= top_k` (if `candidate_k` is omitted, uses `max(top_k, self._default_candidate_k)`).
- Calls `pipeline.embed_query(query)` (timed `embed_ms`) $\to$ `store.query_similar(query_vector, org_id=org_id, authorized_tiers=authorized_tiers, limit=resolved_candidate_k)` (timed `db_ms`).
- If `reranker is None` or `not config.enabled`, slices `candidates[:top_k]` and returns `TwoStageRetrievalResult(..., reranked=False, rerank_ms=0.0)`.
- Otherwise delegates to `reranker.rerank(query, candidates, top_k=top_k)` and records `total_ms = embed_ms + db_ms + rerank_ms`.

---

## 5. Independent FastAPI Reranking Service (`services/reranking-service/`)

```text
services/reranking-service/
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── app/
│   ├── __init__.py
│   ├── config.py     # ServiceSettings (from_env, fail-closed auth checks)
│   ├── errors.py     # Contract §3 JSON error envelope & exception handlers
│   ├── auth.py       # Internal service token verification (hmac.compare_digest)
│   ├── schemas.py    # Strict Pydantic v2 schemas (extra="forbid")
│   ├── model.py      # CrossEncoderManager (load/unload, threadpool inference, truncation logging)
│   └── main.py       # FastAPI factory, lifespan, /health/live, /health/ready, /v1/rerank
└── tests/
    ├── __init__.py
    ├── test_service_api.py
    └── test_service_model.py
```

### Key FastAPI Design Rules
1. **App Factory (`create_app(settings=None, model_manager=None)`):** Enables clean dependency injection of a deterministic stub `model_manager` in Tier 1 `TestClient` tests without downloading model weights.
2. **Non-Blocking Inference Execution:** `POST /v1/rerank` MUST be defined as a synchronous `def` endpoint (so FastAPI executes it on AnyIO's worker threadpool rather than blocking the async event loop and stalling `/health/live`), guarded by a bounded `threading.BoundedSemaphore` (`max_concurrent_requests`) with immediate `503 SERVICE_UNAVAILABLE` if acquisition times out.
3. **Zero Database or Corpus Coupling:** `services/reranking-service/` contains zero imports of `psycopg`, `pgvector`, `src.rag`, or `data/raw/`.

---

## 6. HTTP API Endpoint and Exact Request/Response Schemas

### 6.1 Standardized Error Envelope (Contract v3.0 §3)
All `4xx`/`5xx` HTTP responses (including Pydantic `RequestValidationError`, `HTTPException`, auth failures, and unhandled exceptions) return:
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Sanitized description with zero raw query/chunk echo.",
    "details": null
  }
}
```
Error code mapping:
- `401 UNAUTHORIZED`: Missing or invalid service authentication token.
- `422 VALIDATION_ERROR`: Malformed JSON, extra forbidden fields, invalid types, non-positive `top_k`, duplicate `candidate_index`, or exceeding `max_candidates` / character bounds. *(Override FastAPI's default `{"detail": ...}` handler so `422` strictly uses Contract §3 envelope and never echoes `input` strings!)*
- `503 SERVICE_UNAVAILABLE`: Model not loaded/ready or inference concurrency queue saturated.
- `500 INTERNAL_ERROR`: Unexpected inference error or non-finite logit (sanitized).

### 6.2 `POST /v1/rerank` — Request Schema (`RerankRequest`)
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

#### Exact Pydantic v2 Field Constraints (`ConfigDict(extra="forbid")`)
- **`RerankRequest` (`extra="forbid"`):**
  - `query`: `str`, stripped non-empty (`len(query.strip()) >= 1`), `len(query) <= settings.max_query_chars` (default `4096`).
  - `top_k`: `Optional[int] = None`. Strict integer check (reject `bool` and floats); when non-`None`, `1 <= top_k <= settings.max_candidates`.
  - `candidates`: `List[RerankCandidateIn]`, `0 <= len(candidates) <= settings.max_candidates` (default `50`).
  - Request validator: all `candidate_index` values in `candidates` MUST be unique (`len(set(indices)) == len(candidates)`).
- **`RerankCandidateIn` (`extra="forbid"`):**
  - `candidate_index`: `StrictInt` (reject `bool`), `>= 0`.
  - `content`: `str`, stripped non-empty (`len(content.strip()) >= 1`), `len(content) <= settings.max_content_chars` (default `16384`).
- **Metadata Prohibition:** Any extra fields on request or candidate objects (e.g., `metadata`, `access_level`, `document_id`, `org_id`, `retrieval_score`) are **rejected with `422 VALIDATION_ERROR`**.

### 6.3 `POST /v1/rerank` — Response Schema (`RerankResponse`, HTTP `200 OK`)
```json
{
  "request_id": "e1b8e9a0-6e8a-4d1c-9f2a-1234567890ab",
  "model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2",
  "candidate_count": 2,
  "returned_count": 2,
  "inference_ms": 18.421,
  "results": [
    {
      "candidate_index": 0,
      "rerank_score": 6.4821,
      "rerank_rank": 1
    },
    {
      "candidate_index": 1,
      "rerank_score": -4.112,
      "rerank_rank": 2
    }
  ]
}
```
- **Deterministic Ordering:** `results` sorted by `(-rerank_score, candidate_index)` so exact score ties preserve Stage-1 order.
- **Slicing:** If `top_k is None`, returns all `len(candidates)` items; if `top_k is not None`, returns `sorted_items[:top_k]` (`returned_count == min(top_k, len(candidates))`).
- **Empty Candidates (`candidates=[]`):** Returns `200 OK` with `candidate_count=0`, `returned_count=0`, `inference_ms=0.0`, `results=[]`.
- **Correlation Header:** Echo `X-Request-ID` in response HTTP headers and `request_id` field (generating a UUID v4 if omitted or sanitizing incoming header to safe `[A-Za-z0-9_-]{1,64}` characters).

---

## 7. Candidate Identity and Metadata Integrity

Candidate identity and tenant/access-control metadata are protected by **defense-in-depth** across both the wire boundary and client reconstruction:

1. **Minimal Wire Exposure:** Because `document_id`, `chunk_index`, `chunk_id`, `title`, `access_level`, `retrieval_score`, and arbitrary metadata never leave the RAG process, the reranking service cannot read, modify, drop, or spoof them.
2. **Authoritative Local Retention:** `HttpRerankerClient.rerank(query, candidates, top_k=...)` holds the original `candidates: Sequence[KBArticleResult]` in a local tuple (`auth_candidates = tuple(candidates)`).
3. **Fail-Closed Client Verification (`reconstruct_reranked_results`):** Before returning any results, the client MUST verify:
   - `expected_count = len(auth_candidates) if top_k is None else min(top_k, len(auth_candidates))`
   - `response.candidate_count == len(auth_candidates)`
   - `response.returned_count == expected_count` and `len(response.results) == expected_count`
   - For every item at 1-based position `pos` (`1..expected_count`):
     - `item.candidate_index` is an `int` and NOT a `bool`
     - `0 <= item.candidate_index < len(auth_candidates)`
     - `item.candidate_index` has not appeared earlier in `response.results` (zero duplicates)
     - `item.rerank_rank == pos`
     - `isinstance(item.rerank_score, (int, float))` and not `isinstance(..., bool)` and `math.isfinite(item.rerank_score)`
   - Any violation raises `RerankerResponseError` (even if `top_k` matched count, a duplicate or unknown index aborts immediately).
4. **Authoritative Local Reconstruction:** For each validated `item`, the client resolves `orig = auth_candidates[item.candidate_index]` and constructs `RerankedResult` using `orig.document_id`, `orig.chunk_index`, `orig.chunk_id`, `orig.title`, `orig.content`, `orig.access_level`, and `retrieval_score=orig.similarity_score`, storing `rerank_score=float(item.rerank_score)` separately.

---

## 8. Cross-Encoder Model Integration

### 8.1 Selected Default Model & Trade-Offs
- **Default Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (6-layer MiniLM, ~22.7M parameters, ~80–90 MB weights, 512-token sequence limit, trained on MS MARCO passage ranking).
- **Justification:**
  - Jointly attends across `[CLS] query [SEP] content [SEP]`, directly addressing M7's boilerplate intro (`Purpose`/`Scope`/`Introduction`) ranking bias without needing heavy XLM-RoBERTa models (`BAAI/bge-reranker-base`, ~278M params) that incur high RAM and CPU latency on CPU-only hosts (`torch 2.5.1+cpu`).
  - Same MiniLM family as `all-MiniLM-L6-v2` and natively supported via `sentence_transformers.CrossEncoder`.
  - Configurable via `RERANKER_MODEL_NAME` so `cross-encoder/ms-marco-MiniLM-L-12-v2` or other cross-encoders can be benchmarked without code changes.

### 8.2 Input Text, Sequence Truncation (`only_second`), and Raw-Logit Compatibility
- **Verified `sentence-transformers==3.3.1` `CrossEncoder` API Behavior:**
  - Direct inspection of `sentence_transformers.cross_encoder.CrossEncoder` shows that `CrossEncoder.predict()` delegates batching to `smart_batching_collate_text_only()`, which hardcodes `self.tokenizer(*texts, padding=True, truncation="longest_first", return_tensors="pt", max_length=self.max_length)`. Neither `CrossEncoder.__init__()` nor `CrossEncoder.predict()` exposes a `truncation` parameter.
  - Additionally, when `num_labels == 1` and `sbert_ce_default_activation_function` is unset in model config, `CrossEncoder.__init__()` defaults `default_activation_function` to `nn.Sigmoid()` rather than raw logits (`nn.Identity()`).
- **Exact Implementation Approach (`CrossEncoderManager` in `app/model.py`):**
  1. **Compatible Loading (`max_length = 512`):** Load via `CrossEncoder(model_name, max_length=settings.max_length, device=settings.device, local_files_only=settings.local_files_only, default_activation_function=torch.nn.Identity())` so `CrossEncoder` continues to manage `config`, `model` (`AutoModelForSequenceClassification`), `tokenizer` (`AutoTokenizer`), and `_target_device` cleanly.
  2. **Complete Query Preservation Guard:** Before batching, tokenize `query` once without special tokens (`tokenizer(query, add_special_tokens=False, truncation=False)["input_ids"]`). If `len(query_ids) > settings.max_length - 3` (i.e., `> 509` tokens for `max_length=512`; note upstream M5 `EmbeddingPipeline.embed_query` already caps queries at `256` WordPiece tokens), reject with `422 VALIDATION_ERROR` rather than silently truncating query tokens.
  3. **Candidate-Only Truncation (`truncation="only_second"`):** Tokenize mini-batches directly via `cross_encoder.tokenizer([query] * len(batch), batch, padding=True, truncation="only_second", max_length=settings.max_length, return_tensors="pt")`. Because `len(query_ids) <= max_length - 3`, `truncation="only_second"` preserves 100% of the query and truncates **only** candidate `content` when combined length exceeds `512` tokens.
  4. **Truncation Detection & Content-Free Logging:** Check untruncated pair lengths against `settings.max_length` (all `113` current M3 corpus chunks are `38–169` estimated tokens and fit without truncation); if any candidate is truncated, emit a content-free warning (`reranker_input_truncated`, logging only `request_id`, `candidate_index`, and `max_length`).
  5. **Raw-Logit Scoring Preservation:** Move tokenized tensors to `cross_encoder._target_device`, ensure `cross_encoder.model.eval()`, execute `with torch.inference_mode(): logits = cross_encoder.model(**encoded, return_dict=True).logits`, extract scalar raw logits (`logits.squeeze(-1)` when `num_labels == 1`), and verify `math.isfinite` on every score. This yields exact raw cross-encoder logits identical to `CrossEncoder.predict(..., activation_fct=torch.nn.Identity())` while enforcing `"only_second"` truncation.
- **Score Semantics:** Raw logits are stored in `rerank_score` (kept full float in runtime `RerankedResult`). `retrieval_score` retains the Stage-1 cosine similarity untouched.

---

## 9. Model Loading, Lifecycle, and Inference Behavior

### 9.1 FastAPI `lifespan` Startup & Shutdown (`app/main.py`, `app/model.py`)
1. **Configuration & Auth Pre-Flight (First):** Validate `ServiceSettings` (including fail-closed auth check §10.1) **before** loading heavy ML weights so misconfigured containers fail fast.
2. **Startup Model Load:** Unless an injected test `CrossEncoderManager` stub is supplied, `lifespan` loads `CrossEncoder` during startup (respecting `RERANKER_LOCAL_FILES_ONLY` and `default_activation_function=torch.nn.Identity()`), sets `model.eval()`, and executes an optional warm-up pass (`score("warmup query", ["warmup passage"])`) so the first live request avoids cold-start JIT overhead.
3. **Readiness Flag:** `model_manager.is_ready` transitions to `True` only after load (+ warm-up) succeeds; on shutdown, `unload()` releases references (`self._model = None`, `gc.collect()`) and marks `is_ready = False`.

### 9.2 Inference Execution Rules (`CrossEncoderManager.score`)
- **CPU / Device Execution:** Tokenizes query/content pairs in mini-batches of `settings.batch_size` (default `32`) using `truncation="only_second"` (§8.2) and executes `cross_encoder.model(**encoded, return_dict=True)` under `with torch.inference_mode():`.
- **Finite Output Check:** Converts output scores to Python `float`s and verifies `math.isfinite(score)` for every item; raises internal inference error if `NaN`/`Inf` or length mismatch occurs.
- **Concurrency Guard:** Acquires `threading.BoundedSemaphore(settings.max_concurrent_requests)` with bounded wait timeout (`settings.queue_timeout_seconds`, e.g. `5.0s`); if saturated, returns `503 SERVICE_UNAVAILABLE` rather than exhausting CPU/RAM.

---

## 10. Authentication and Health Endpoints

### 10.1 Service-to-Service Authentication Policy (`app/auth.py`)
- **Production Default (Secure-by-Default):**
  - `RERANKER_ENV` defaults to `"production"`.
  - `RERANKER_AUTH_REQUIRED` defaults to `True`.
- **Fail-Closed Startup Validation:**
  - If `RERANKER_AUTH_REQUIRED=true` and `RERANKER_API_KEY` is missing, `None`, or whitespace-only, `ServiceSettings` MUST raise a fatal configuration error during startup and refuse to boot. **Silent fallback to unauthenticated mode is strictly prohibited.**
  - If `RERANKER_ENV == "production"` and `RERANKER_AUTH_REQUIRED=false`, `ServiceSettings` MUST also raise a fatal configuration error (unauthenticated production deployment is forbidden).
- **Explicit Local Development Opt-Out:**
  - Unauthenticated requests are allowed **only** when both `RERANKER_ENV=development` AND `RERANKER_AUTH_REQUIRED=false` are explicitly configured.
- **Token Verification on `POST /v1/rerank`:**
  - Accepts either `Authorization: Bearer <token>` or `X-Internal-Service-Token: <token>`.
  - Compares presented token against `settings.api_key` using `hmac.compare_digest` (constant-time comparison).
  - Missing, malformed, or mismatched credentials return HTTP `401` with Contract §3 `{"error": {"code": "UNAUTHORIZED", ...}}`.
- **Zero Secret Exposure Across All Channels:**
  - Service secrets (`RERANKER_API_KEY`, `RAG_RERANKER_API_KEY`, and incoming auth header values) MUST NEVER appear in **logs** (startup, request, auth failure, or exception tracebacks), **health responses** (`/health/live`, `/health/ready`), **error messages** (`401`/`422`/`500`/`503` envelopes or client exceptions), or **configuration representations** (`ServiceSettings` and `RerankerConfig` MUST mask/omit `api_key` in `__repr__`, `__str__`, and serialized config/metadata outputs).

### 10.2 Health Endpoint Exposure & Auth Matrix

| Endpoint | Auth Required | Purpose | Response & Exposure Rules |
|---|---|---|---|
| `GET /health/live` | No | Process liveness probe | `200 OK` `{"status": "alive"}`. Non-blocking; exposes no model/config/tenant data. |
| `GET /health/ready` | No | Dependency/model readiness probe | `200 OK` `{"status": "ready", "model_name": ..., "device": ..., "max_length": ...}` when `is_ready=True`; `503 SERVICE_UNAVAILABLE` (Contract §3 envelope) otherwise. Intended for internal network / container orchestrators only. |
| `POST /v1/rerank` | Yes when `auth_required=True` | Candidate reranking | `200 OK` `RerankResponse` (or `401`/`422`/`503`/`500` Contract §3 envelope). |

---

## 11. Configuration and Environment Variables

### 11.1 RAG-Side Client (`src/rag/reranking/models.py` — `RerankerConfig.from_env()`)
| Variable | Default | Description |
|---|---|---|
| `RAG_RERANKER_ENABLED` | `true` | Master toggle for reranking in `RerankingRetriever`. |
| `RAG_RERANKER_BASE_URL` | `http://127.0.0.1:8001` | Base URL of the independent reranking service. |
| `RAG_RERANKER_API_KEY` | `""` (unset) | Shared internal service token (omitted from headers if unset). |
| `RAG_RERANKER_CONNECT_TIMEOUT_SECONDS` | `2.0` | TCP/TLS connect timeout for `httpx`. |
| `RAG_RERANKER_READ_TIMEOUT_SECONDS` | `10.0` | HTTP response read timeout for `httpx`. |
| `RAG_RERANKER_MAX_RETRIES` | `1` | Max retries on transient transport errors or `502`/`503`/`504`. |
| `RAG_RERANKER_RETRY_BACKOFF_SECONDS` | `0.1` | Base exponential backoff delay between transient retries. |
| `RAG_RERANKER_CANDIDATE_K` | `20` | Default Stage-1 candidate fetch count. |
| `RAG_RERANKER_FALLBACK_ON_ERROR` | `false` | **Decision A:** Strict fail-closed default (`false`). |
| `RAG_RERANKER_SKIP_SINGLE_CANDIDATE` | `false` | **Decision B:** Send single candidates (`N==1`) by default (`false`). |

### 11.2 Reranking Service (`services/reranking-service/app/config.py` — `ServiceSettings.from_env()`)
| Variable | Default | Description |
|---|---|---|
| `RERANKER_ENV` | `production` | `"production"` or `"development"`. |
| `RERANKER_AUTH_REQUIRED` | `true` | Requires service token unless `"development"` + `false`. |
| `RERANKER_API_KEY` | `""` (required when auth=true) | Shared internal secret (`repr=False`, masked/omitted in `__str__`, health responses, errors, and logs; template placeholder only in `.env.example`). |
| `RERANKER_HOST` | `127.0.0.1` | Bind host (`0.0.0.0` inside Docker container). |
| `RERANKER_PORT` | `8001` | Listening port (avoids Backend `8000` & DB `5432–5434`). |
| `RERANKER_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder HuggingFace ID or local path. |
| `RERANKER_DEVICE` | `cpu` | `"cpu"`, `"cuda"`, or `"auto"`. |
| `RERANKER_MAX_LENGTH` | `512` | Cross-encoder max sequence length. |
| `RERANKER_BATCH_SIZE` | `32` | Inference batch size inside `CrossEncoder.predict()`. |
| `RERANKER_LOCAL_FILES_ONLY` | `false` | Restrict HuggingFace weight resolution to local cache when `true`. |
| `RERANKER_MAX_CANDIDATES` | `50` | Max candidates accepted per `POST /v1/rerank` request. |
| `RERANKER_MAX_QUERY_CHARS` | `4096` | Max query character length. |
| `RERANKER_MAX_CONTENT_CHARS` | `16384` | Max candidate content character length. |
| `RERANKER_MAX_CONCURRENT_REQUESTS` | `2` | Bounded concurrency semaphore limit. |
| `RERANKER_QUEUE_TIMEOUT_SECONDS` | `5.0` | Max wait for concurrency semaphore before returning `503`. |
| `RERANKER_LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`/`INFO`/`WARNING`/`ERROR`). |

---

## 12. Dependency Separation

| Environment | File | Packages | Rationale |
|---|---|---|---|
| **RAG Core & Client** | Root [requirements.txt](file:///home/akshit/Rag-pipeline-Customer-Support/requirements.txt) | Existing M1–M7 deps (`sentence-transformers`, `transformers`, `torch`, `psycopg[binary]`, `psycopg-pool`, `pgvector`) + **`httpx>=0.27.0,<0.29.0`** | Adds `httpx` for persistent connection pooling, separate connect/read timeouts, and `MockTransport` testing. Keeps `fastapi`, `uvicorn`, and `pydantic` out of the core RAG library. |
| **Independent Reranking Service** | `services/reranking-service/requirements.txt` | `fastapi>=0.115.0,<0.116.0`, `uvicorn[standard]>=0.32.0,<0.35.0`, `pydantic>=2.9.0,<3.0.0`, `sentence-transformers>=3.0.0,<3.4.0`, `transformers>=4.40.0,<4.48.0`, `torch>=2.2.0,<2.6.0`, `httpx>=0.27.0,<0.29.0` | Isolates FastAPI/Uvicorn/ML inference inside the standalone service environment/container and **excludes `psycopg`, `psycopg-pool`, and `pgvector`** so the service has no DB driver capability. |

- **Docker Packaging (`services/reranking-service/Dockerfile` & `docker-compose.yml`):**
  - `python:3.10-slim` base, CPU PyTorch wheel index (`https://download.pytorch.org/whl/cpu`), non-root `appuser`, HF cache volume mount or optional build-arg pre-fetch (`PREFETCH_MODEL`), port `127.0.0.1:${RERANKER_PORT:-8001}:8001`, and `HEALTHCHECK` against `/health/live`.

---

## 13. Error Handling, Timeout, and Retry Policies

1. **Client Timeouts (`httpx.Timeout`):** Separate `connect_timeout_seconds` (`2.0s`) and `read_timeout_seconds` (`10.0s`). Connect/read/pool timeouts map to `RerankerTimeoutError` after exhausting allowed retries.
2. **Retryable vs. Non-Retryable Failures:**
   - **Retry (up to `max_retries`, default `1`, with `retry_backoff_seconds * (2 ** attempt)`):** `httpx.TimeoutException`, `httpx.TransportError`, and HTTP `502`, `503`, `504`.
   - **Never Retry (Fail Immediately):**
     - HTTP `401` / `403` $\to$ `RerankerAuthError`
     - HTTP `400` / `422` $\to$ `RerankerResponseError` (or `RerankerValidationError`)
     - HTTP `500` or unexpected `4xx` $\to$ `RerankerConnectionError` / `RerankerResponseError`
     - Malformed JSON or candidate-index integrity failure $\to$ `RerankerResponseError`
3. **Evaluation Safety:** Retries never alter `candidates`, `top_k`, or `org_id`/`authorized_tiers`.

---

## 14. Strict and Optional Fallback Behavior (Approved Decision A)

- **Default (`RAG_RERANKER_FALLBACK_ON_ERROR=false` — Strict Mode):**
  - On any `RerankerTimeoutError`, `RerankerConnectionError`, `RerankerAuthError`, or `RerankerResponseError`, `HttpRerankerClient` and `RerankingRetriever` **raise the `RerankerError` directly** (fail-closed).
  - Evaluation runs (`src/rag/evaluation/`) MUST use strict mode by default (`fallback_on_error=False`) so reranking service outages, timeouts, or integrity errors are never silently masked as baseline results.
- **Optional Fallback Mode (`RAG_RERANKER_FALLBACK_ON_ERROR=true`):**
  - Catches **only transient transport/availability failures** (`RerankerTimeoutError`, `RerankerConnectionError`), logs a privacy-safe warning (`reranker_fallback_activated`, including exception class and `request_id` only), and returns Stage-1 retrieval order sliced to `top_k` with `reranked=False`, `rerank_score=None`, and `fallback_reason`.
  - **Fail-Closed Exception Rule:** `RerankerValidationError`, `RerankerConfigError`, `RerankerAuthError`, and `RerankerResponseError` (e.g., tampered candidate indices) MUST still raise even if `fallback_on_error=True`—fallback applies strictly to transient service unavailability, never to invalid inputs, misconfigured auth, or tampered responses.

---

## 15. Single-Candidate Behavior (Approved Decision B)

- **Empty Candidates (`len(candidates) == 0`):** Always short-circuits locally in `HttpRerankerClient` / `MockRerankerClient` with zero HTTP calls, returning `RerankBatchResult(results=(), reranked=False, model_name=self.model_name, rerank_ms=0.0)`.
- **Single Candidate (`len(candidates) == 1`):**
  - **Default (`skip_single_candidate=False`):** The single candidate IS sent to `POST /v1/rerank`. This guarantees uniform `rerank_score` population and consistent `rerank_ms` latency telemetry across all evaluation queries (and validates service availability consistently).
  - **Optional Optimization (`skip_single_candidate=True`):** May short-circuit locally without an HTTP call, returning the single `KBArticleResult` wrapped as `RerankedResult(..., rerank_score=None, original_rank=1, rerank_rank=1)` and `reranked=False`, `rerank_ms=0.0`.

---

## 16. Integration with Existing M5/M6 Retrieval

- **Zero Breaking Changes:** `EmbeddingPipeline.embed_query(query)` and `PgVectorStore.query_similar(query_vector, org_id, authorized_tiers, limit=...)` are invoked strictly through their existing signatures (`QueryEmbeddingProtocol` and `RetrievalStoreProtocol`).
- **Contract v3.0 §5 Compatibility:** `RerankedResult.to_contract_dict()` outputs the exact §5 `retrieve_kb` fields (`document_id`, `chunk_index`, `title`, `content`, `access_level`, `similarity_score`), preserving Stage-1 cosine `similarity_score` while `RerankedResult` also exposes `rerank_score`, `original_rank`, and `rerank_rank` for callers and evaluation diagnostics.

---

## 17. M7 Evaluation Integration and Comparison Protocol (`src/rag/evaluation/`)

### 17.1 Controlled Evaluation Modes (A vs. B)
M7's existing read-only/stateful security suites remain referred to as **M7 Security Mode A** and **M7 Security Mode B**. For M8 quality comparison over `eval/datasets/kb_eval_v1.json`:

1. **Evaluation Mode A — Original Retrieval Without Reranking (Baseline):**
   `Query -> EmbeddingPipeline.embed_query -> PgVectorStore.query_similar(limit=20) -> Original ranking -> M7 metrics (K=1,3,5,10,20)`
2. **Evaluation Mode B — Retrieval Followed by Reranking:**
   `Query -> EmbeddingPipeline.embed_query -> PgVectorStore.query_similar(limit=candidate_k=20) -> HttpRerankerClient.rerank(top_k=None) -> Reranked candidates -> M7 metrics (K=1,3,5,10,20)`

**Controlled Invariants:** Both Mode A and Mode B retrieve the exact same `20` Stage-1 candidates (`limit=20` / `candidate_k=20`) per query using identical M7 retrieval settings: `eval/datasets/kb_eval_v1.json` (`28` quality + `15` security cases), `data/raw/` corpus (`10` docs / `113` chunks in `localhost:5434/rag_storage_db`), `all-MiniLM-L6-v2` embeddings, and `PgVectorStore.query_similar` exact cosine scan with SQL tenant/tier prefiltering.

### 17.2 Candidate-Set Preservation & Evaluation Integrity Requirements
- **Strict Separation:** Candidate-set coverage is controlled by Stage-1 `PgVectorStore` (`candidate_k=20`); ranking quality is controlled by Stage-2 reranking.
- **Pre-Metric Candidate-Set Equality Gate in `RetrievalEvaluator`:** When `reranker is not None` and `top_k=None` (reranking the full 20-candidate pool), the evaluator MUST verify exact per-query candidate-set equality (`{(r.document_id, r.chunk_index)}` and `{r.chunk_id}` when non-`None`) between the Stage-1 retrieved list and the post-rerank list **before** calculating comparative ranking metrics, failing immediately with `EvaluationExecutionError` on any mismatch.
- **Metric Invariance vs. Smaller-K Flexibility:** When all `20` candidates are reranked without additions or losses (`candidate_k=20, top_k=None`), **`Hit Rate@20` and `Recall@20` MUST remain unchanged** (`0.9643`, identical to Mode A). Any deviation in `HR@20` or `Recall@20` indicates candidate loss, duplication, or an evaluation integration error and MUST fail verification. All smaller-$K$ metrics ($K \in \{1, 3, 5, 10\}$—including `HR@K`, `Recall@K`, `Precision@K`, `MRR@K`, and `nDCG@K`) remain completely unconstrained and free to improve or decline based on actual reranking quality.
- **Latency Measurement:** Run 3 warm rounds after warmup at production-representative `candidate_k=20, top_k=5` (separately from `top_k=None` quality pass), recording `embed_ms`, `db_ms`, `rerank_ms`, and `total_ms` (`embed_ms + db_ms + rerank_ms`).
- **Baseline Preservation & CLI Flags:**
  - `RetrievalEvaluator(..., reranker=None, candidate_k=None, baseline_summary_path=None)`: when `reranker=None`, behavior is 100% identical to M7 (`retrieval_mode="exact_cosine_scan"`).
  - When `reranker` is supplied: `retrieval_mode="exact_cosine_scan_with_rerank"`, `run_metadata` records `reranker_model` and `candidate_k`, and CLI supports `--rerank`, `--reranker-url`, `--candidate-k`, and `--compare-baseline eval/reports/m7_baseline/evaluation_summary.json`.
  - M8 reports write to a distinct output directory (e.g. `eval/reports/m8_reranked/`), never overwriting `eval/reports/m7_baseline/`.

---

## 18. Security and Privacy Requirements

1. **Zero Independent Retrieval / Zero DB Access:** `services/reranking-service/` has no DB drivers, DSNs, or corpus paths.
2. **Pre-Rerank Tenant & Tier Filtering:** `PgVectorStore.query_similar()` enforces `WHERE org_id = ... AND access_level = ANY(...)` + RLS before reranking. `org_id` and `access_level` are never sent to the reranking service.
3. **Candidate Identity & Metadata Integrity:** Minimal wire schema (`extra="forbid"`) + strict client `candidate_index` bounds/uniqueness/count checks + local `KBArticleResult` reconstruction.
4. **Fail-Closed Auth Defaults:** `RERANKER_AUTH_REQUIRED=true` in production with fatal startup failure if `RERANKER_API_KEY` is missing; explicit `RERANKER_ENV=development` + `RERANKER_AUTH_REQUIRED=false` required for unauthenticated local dev.
5. **Privacy-Safe Logging, Error Handling & Config Hygiene:** Neither `src/rag/reranking/` nor `services/reranking-service/` may log `query`, `content`, `title`, or secrets (`RERANKER_API_KEY`, `RAG_RERANKER_API_KEY`, auth headers) at any log level or expose them in HTTP error payloads, `/health/*` responses, or `repr()`/`str()` configuration representations. Logs contain only `request_id`, counts, timings, status codes, and sanitized exception/error codes.
6. **Untrusted Data Treatment & DoS Caps:** `query` and `content` are tokenized strictly as untrusted data strings; bounded by `max_candidates=50`, `max_query_chars=4096`, `max_content_chars=16384`, and `max_concurrent_requests=2`.

---

## 19. Testing Strategy and Acceptance Criteria

### 19.1 Test Matrices
- **`services/reranking-service/tests/test_service_api.py` (Tier 1 Offline):**
  - `/health/live` (`200`) and `/health/ready` (`503` unready vs. `200` ready).
  - `POST /v1/rerank` ordering, tie-breaking `(-rerank_score, candidate_index)`, `top_k` slicing / `top_k=None` / `top_k > N`, `candidates=[]`.
  - Schema rejections (`422` Contract §3 envelope): extra fields (`metadata`, `access_level`, `document_id`) rejected, empty query/content, duplicate `candidate_index`, `bool` values, exceeding `max_candidates`.
  - Auth matrix: fatal config error on missing secret with `auth_required=True` or `env="production"` + `auth_required=False`; `401` on bad/missing token; explicit dev opt-out; `repr(settings)`/`str(settings)`, `/health/live`, `/health/ready`, and `401`/`422`/`500` error envelopes exclude `api_key`.
  - Truncation & concurrency: query-token overflow (`> 509` tokens) returns `422` without truncating query; long candidate content uses `truncation="only_second"` preserving the full query; concurrency semaphore saturation (`503`); `caplog` zero-content/zero-secret logging assertions.
- **`services/reranking-service/tests/test_service_model.py` (Tier 2 Live Model, `@pytest.mark.skipif`):**
  - Cached `cross-encoder/ms-marco-MiniLM-L-6-v2` (`local_files_only=True`) outranks boilerplate `Purpose`/`Scope` text for policy queries, produces raw logits (matching `CrossEncoder(..., activation_fct=nn.Identity())`, not sigmoid-clamped), preserves full query under `only_second` truncation on long candidate text, and passes `/health/ready`.
- **`tests/test_m8_reranking.py` (Tier 1 Offline + Tier 2 Live Integration):**
  - Tier 1: `RerankerConfig` validation (`from_env`, Decision A & B defaults); `HttpRerankerClient` via `httpx.MockTransport` (minimal payload check, timeouts, transient `503` retries, non-retry on `401`/`422`, Decision A strict vs. fallback, Decision B `N==1` dispatch vs. `N==0` short-circuit); tampered response rejection (unknown/out-of-range/duplicate/`bool` `candidate_index`, wrong count, `NaN`/`Inf` score); authoritative `KBArticleResult` reconstruction (`retrieval_score` preserved); `RerankingRetriever` + `RetrievalEvaluator` candidate-set invariance check; `caplog` privacy.
  - Tier 2 (`@skip_if_no_db`, `@skip_if_no_reranker`): live DB + live reranking service running M7 Security Mode A (`15/15` cases, `0` leaks) and adversarial prefilter verification.

### 19.2 Milestone M8 Acceptance Criteria
1. `services/reranking-service/` operates as an independent FastAPI process/container with zero `src/rag/` imports and zero DB dependencies.
2. `src/rag/reranking/` uses `httpx`, sends minimal candidate fields only, enforces Decision A (`fallback_on_error=False`) and Decision B (`skip_single_candidate=False`), validates candidate indices fail-closed, and reconstructs results from authoritative local `KBArticleResult` objects with `retrieval_score` and `rerank_score` separated.
3. Production auth fails closed on missing secrets; `/health/live` and `/health/ready` match Contract §3.
4. `eval/datasets/kb_eval_v1.json` Mode A vs. Mode B evaluation passes with `0` security leaks (`15/15`), candidate-set equality (`28/28`), `HR@20`/`Recall@20` invariance (`0.9643`), and documented metrics/latencies in `docs/experiments/08-reranking-evaluation.md`.
5. All `278` existing M1–M7 tests pass unmodified; all new tests in `tests/test_m8_reranking.py` and `services/reranking-service/tests/` pass; Docker build and healthchecks succeed.

---

## 20. Implementation Stages and Approval Gates

Each stage MUST be implemented independently, verified by its tests, and explicitly approved by the user before beginning the next stage.

### Stage 0 — Specification Review & Dependency Approval (Current Gate)
- **Objective:** Review and approve `docs/specs/SPEC-08-reranking-service.md` and authorize dependency additions (`httpx` in root; FastAPI/Uvicorn/Pydantic/ML in service environment).
- **Dependencies:** Approved M8 plan ([08-reranking-service-plan.md](../plans/08-reranking-service-plan.md)).
- **Files Created / Modified:** `docs/specs/SPEC-08-reranking-service.md` (created), `docs/plans/08-reranking-service-plan.md` (Decisions A & B recorded).
- **Implementation Details:** None (specification-only gate).
- **Independent Tests:** Spec consistency audit against `CONTRACTS.md` §3/§5 and M7 evaluation models.
- **Acceptance Criteria:** Explicit user approval of `SPEC-08` and Stage 1 authorization.
- **Approval Gate:** **STOP — Wait for explicit `SPEC-08` approval before Stage 1.**

### Stage 1 — RAG-Side Reranking Abstractions, Models & Mock Client (`src/rag/reranking/`)
- **Objective:** Implement `exceptions.py`, `models.py`, `BaseRerankerClient`, `reconstruct_reranked_results`, `MockRerankerClient`, and `__init__.py`.
- **Dependencies:** Stage 0 (`SPEC-08` approved).
- **Files Created / Modified:** Create `src/rag/reranking/{__init__.py,exceptions.py,models.py,client.py}` (base + reconstruction + mock); create `tests/test_m8_reranking.py` (Stage 1 tests).
- **Implementation Details:** Config validation, Decision A/B defaults, strict `bool`/finite checks, authoritative reconstruction helper, offline mock client.
- **Independent Tests:** Tier 1 offline unit tests for config, models, `MockRerankerClient`, `to_contract_dict()`, and candidate-index integrity rejections.
- **Acceptance Criteria:** Stage 1 unit tests pass 100% offline; `278` M1–M7 tests pass.
- **Approval Gate:** Present Stage 1 results and wait for explicit approval before Stage 2.

### Stage 2 — Independent FastAPI Reranking Service Core & Tier 1 Tests (`services/reranking-service/`)
- **Objective:** Implement standalone FastAPI service (`config.py`, `errors.py`, `auth.py`, `schemas.py`, `model.py`, `main.py`) with injectable model manager and Tier 1 `TestClient` suite.
- **Dependencies:** Stage 0 (`SPEC-08` approved); service virtualenv dependencies (`fastapi`, `uvicorn`, `pydantic`, `httpx`) approved for installation.
- **Files Created / Modified:** Create `services/reranking-service/requirements.txt`, `services/reranking-service/app/{__init__.py,config.py,errors.py,auth.py,schemas.py,model.py,main.py}`, `services/reranking-service/tests/{__init__.py,test_service_api.py}`.
- **Implementation Details:** `ServiceSettings` fail-closed auth checks, Contract §3 error handlers, `extra="forbid"` schemas, sync threadpool `/v1/rerank` + semaphore, `/health/live`, `/health/ready`, privacy-safe logging.
- **Independent Tests:** Tier 1 FastAPI `TestClient` suite with stubbed model manager covering endpoints, schemas, auth failure/opt-out, semaphore `503`, and `caplog` privacy.
- **Acceptance Criteria:** All `test_service_api.py` tests pass offline; zero `src/rag/` or DB imports.
- **Approval Gate:** Present Stage 2 results and wait for explicit approval before Stage 3.

### Stage 3 — RAG `httpx` Client & Two-Stage `RerankingRetriever`
- **Objective:** Implement `HttpRerankerClient` (via `httpx`) and `RerankingRetriever` integrating Stage-1 retrieval with Stage-2 HTTP reranking.
- **Dependencies:** Stage 1, Stage 2 (locked `/v1/rerank` HTTP behavior), and root `httpx` installation approval.
- **Files Created / Modified:** Update root `requirements.txt` (`httpx`), `.env.example`, `src/rag/reranking/client.py`, `src/rag/reranking/__init__.py`; create `src/rag/reranking/retriever.py`; extend `tests/test_m8_reranking.py`.
- **Implementation Details:** `httpx.Client` pooling, connect/read timeouts, bounded transient retries, Decision A strict/fallback handling, Decision B `N==1` dispatch vs. `N==0` short-circuit, authoritative reconstruction, `RerankingRetriever.retrieve()`.
- **Independent Tests:** Tier 1 offline tests via `httpx.MockTransport` (minimal payload verification, timeouts, `503` retries, `401`/`422` non-retry, tampered index rejection, Decision A/B coverage, `RerankingRetriever` with `DeterministicMockEmbeddingClient` + mock store, `caplog` privacy).
- **Acceptance Criteria:** All Stage 3 offline tests and `278` M1–M7 tests pass cleanly.
- **Approval Gate:** Present Stage 3 results and wait for explicit approval before Stage 4.

### Stage 4 — Real Cross-Encoder Model Integration & Docker Packaging
- **Objective:** Wire real `cross-encoder/ms-marco-MiniLM-L-6-v2` inference in `CrossEncoderManager`, verify live model tests, and build Docker packaging.
- **Dependencies:** Stage 2, Stage 3, and explicit approval to download/cache `cross-encoder/ms-marco-MiniLM-L-6-v2` weights.
- **Files Created / Modified:** Update `services/reranking-service/app/model.py` (if needed), create `services/reranking-service/tests/test_service_model.py`, `Dockerfile`, `docker-compose.yml`, `README.md`.
- **Implementation Details:** `CrossEncoder` lifecycle in `lifespan`, `torch.inference_mode()` CPU scoring, truncation logging, non-root `python:3.10-slim` Dockerfile, `127.0.0.1:8001:8001` Compose binding.
- **Independent Tests:** Tier 2 `test_service_model.py` (`local_files_only=True` semantic ranking & finite logits) + live container HTTP smoke check (`/health/live`, `/health/ready`, auth, `/v1/rerank`).
- **Acceptance Criteria:** Container builds and passes healthchecks; `test_service_model.py` passes cleanly.
- **Approval Gate:** Present Stage 4 results and wait for explicit approval before Stage 5.

### Stage 5 — M7 Evaluation Integration & Mode A vs. Mode B Comparison Run
- **Objective:** Add optional reranker integration and candidate-set invariance checks to `src/rag/evaluation/`, run controlled Mode A vs. Mode B evaluation on `kb_eval_v1.json`, and record empirical findings.
- **Dependencies:** Stage 3 and Stage 4 (live reranking service + local `rag_pgvector_db` on port `5434`).
- **Files Created / Modified:** Modify `src/rag/evaluation/{models.py,runner.py,reporter.py,cli.py}`; extend `tests/test_m8_reranking.py`; create `docs/experiments/08-reranking-evaluation.md` (and `eval/reports/m8_reranked/` outputs).
- **Implementation Details:** Optional `reranker` injection (`None` default), per-query candidate-set equality verification, `rerank_ms` latency reporting, `--rerank` / `--reranker-url` / `--candidate-k` / `--compare-baseline` CLI flags.
- **Independent Tests:** Offline unit tests verifying `reranker=None` parity and candidate-set mismatch failure; live Mode A vs. Mode B run verifying `15/15` M7 Security Mode A checks (`0` leaks), `HR@20`/`Recall@20` invariance (`0.9643`), and 3-round latency breakdown.
- **Acceptance Criteria:** `47/47` M7 tests pass; zero security leaks; candidate-set invariance holds on `28/28` queries; M7 baseline files untouched; comparison documented.
- **Approval Gate:** Present Stage 5 empirical results and wait for explicit approval before Stage 6.

### Stage 6 — Documentation Closeout & Full Regression Verification
- **Objective:** Document M8 architecture/operations, update repository navigation and status docs, run all root and service test suites, and complete diff audit.
- **Dependencies:** Stage 5 approved.
- **Files Created / Modified:** Create `docs/design/08-reranking-service.md`; update `docs/README.md`, `docs/ARCHITECTURE.md`, `docs/STATUS.md`, `docs/CHANGELOG.md`.
- **Implementation Details:** Architecture overview, configuration/deployment guide, experiment linkage, changelog entry.
- **Independent Tests:** `.venv/bin/python3 -m pytest -q`, `pytest` inside `services/reranking-service/`, `python -m src.rag.evaluation.cli --validate-only`, and full `git diff` security/privacy review.
- **Acceptance Criteria:** 100% pass across all M1–M8 root and service tests, clean diff, complete completion report.
- **Approval Gate:** Final milestone sign-off prior to any user-authorized Git commit/merge.

---

## 21. Risks, Assumptions, and Unresolved Technical Details

### 21.1 Technical Risks & Mitigations
- **CPU Inference Latency (`rerank_ms`):** Scoring 20 candidates via 6-layer cross-encoder on CPU may add ~30–150+ ms per query depending on thread count and candidate token length; measured empirically in Stage 4/5 with configurable `candidate_k`, `batch_size`, and `torch.set_num_threads`.
- **Event Loop Blocking:** Prevented by using a synchronous `def` FastAPI route for `/v1/rerank` + bounded semaphore.
- **Silent Auth Misconfiguration:** Prevented by defaulting `RERANKER_ENV=production` + `RERANKER_AUTH_REQUIRED=true` and failing startup if `RERANKER_API_KEY` is absent.
- **Candidate Tampering / Loss:** Prevented by minimal request/response schemas, fail-closed index/count checks, authoritative local reconstruction, and Mode A/B candidate-set equality checks.
- **Sensitive Data Leakage:** Prevented by zero raw query/chunk/token logging and sanitized Contract §3 error envelopes.

### 21.2 Assumptions
- `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80–90 MB) performs effectively on English B2B customer-support policy/SOP queries without fine-tuning, and downloading/caching it once will be authorized at Stage 4.
- Local `rag_pgvector_db` (`127.0.0.1:5434`, `rag_storage_db`) remains available for Stage 5 live comparison against `eval/reports/m7_baseline/`.
- Separate Python virtual environment (or Docker container) will be used for `services/reranking-service/` during Stages 2–6 to keep FastAPI/Uvicorn dependencies strictly isolated from root `.venv` / `requirements.txt`.

### 21.3 Remaining Minor Technical Details (Locked During Implementation Review If Needed)
1. **Thread-Count Tuning (`TORCH_NUM_THREADS` / `OMP_NUM_THREADS`):** Default PyTorch CPU threading vs. explicit `RERANKER_NUM_THREADS` env var tuning inside Docker CPU containers (can be benchmarked in Stage 4 without changing API contracts).
2. **Tracked vs. Gitignored M8 Evaluation Artifacts:** Currently `.gitignore` ignores `eval/reports/*` except `!eval/reports/m7_baseline/`. Whether `eval/reports/m8_reranked/` should also be tracked in Git (via a `!eval/reports/m8_reranked/` exception) or kept only as summary tables in `docs/experiments/08-reranking-evaluation.md` will be confirmed at Stage 5/6.
