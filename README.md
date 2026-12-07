# RAG Knowledge Base

Individual development repository for the **RAG Knowledge Base & Evaluation** track of the Multi-Tenant B2B Customer Support AI project.

## Project Goals

- Document ingestion and preprocessing
- Metadata-preserving chunking
- Embedding generation
- Vector retrieval
- Tenant and access-level isolation
- Hybrid retrieval *(proposed M9+)*
- Second-stage cross-encoder reranking *(implemented M8)*
- Retrieval evaluation
- CLI-first testing
- Optional demonstration UI *(deferred per Decision D-001)*

## Current Status

- **Completed & Approved (M1–M8):** Dataset reconnaissance (`M1`), section-aware Markdown chunking (`M2–M3`), local CPU `all-MiniLM-L6-v2` 384-d embeddings (`M4–M5`), PostgreSQL + `pgvector` SQL-prefiltered storage/retrieval with RLS (`M6`), retrieval quality/security evaluation & frozen baseline (`M7`), and an independently deployable FastAPI cross-encoder reranking service (`services/reranking-service/`) + RAG-side `httpx` client & two-stage `RerankingRetriever` (`M8`, `314` root tests + `16` isolated service tests passing).

## Quick Verification

```bash
# Core RAG library & M1-M8 root suite
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python3 -m pytest tests/ -q
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only

# Independent FastAPI reranking service suite (isolated venv)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 services/reranking-service/.venv/bin/python3 -m pytest services/reranking-service/tests/ -q
```

## Documentation & Navigation

- **[docs/README.md](docs/README.md)** — Complete documentation hub (overview, tech stack, pipeline architecture, security model, repository map, setup/reproduction guide, M7/M8 evaluation summaries, and M1–M8 index).
- **[docs/STATUS.md](docs/STATUS.md)** & **[docs/CHANGELOG.md](docs/CHANGELOG.md)** — Milestone tracker, follow-up register, and engineering changelog.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[docs/DECISIONS.md](docs/DECISIONS.md)** — Implemented vs. proposed pipeline stages and accepted decisions (`D-001`–`D-004`).
- **[docs/CONTRACTS.md](docs/CONTRACTS.md)** — Authoritative Shared Team Contract (v3.0 Locked).
- **[docs/design/08-reranking-service.md](docs/design/08-reranking-service.md)** & **[docs/experiments/08-reranking-evaluation.md](docs/experiments/08-reranking-evaluation.md)** — Milestone M8 architecture, Docker/ops guide, and empirical M7 vs. M8 comparison.
- **[docs/experiments/07-baseline-retrieval-evaluation.md](docs/experiments/07-baseline-retrieval-evaluation.md)** — Milestone M7 frozen empirical baseline report.
