# RAG Knowledge Base

Individual development repository for the **RAG Knowledge Base & Evaluation** track of the Multi-Tenant B2B Customer Support AI project.

## Project Goals

- Document ingestion and preprocessing
- Metadata-preserving chunking
- Embedding generation
- Vector retrieval
- Tenant and access-level isolation
- Hybrid retrieval *(proposed M10+)*
- Second-stage cross-encoder reranking *(implemented M8)*
- Asynchronous PDF document ingestion pipeline & FastAPI API *(implemented M9)*
- Retrieval evaluation
- CLI-first testing
- Optional demonstration UI *(deferred per Decision D-001)*

## Current Status

- **Completed & Approved (M1–M8) & M9 Complete (Ready for PR Review):** Dataset reconnaissance (`M1`), section-aware Markdown chunking (`M2–M3`), local CPU `all-MiniLM-L6-v2` 384-d embeddings (`M4–M5`), PostgreSQL + `pgvector` SQL-prefiltered storage/retrieval with RLS (`M6`), retrieval quality/security evaluation & frozen baseline (`M7`), independent FastAPI cross-encoder reranking service (`services/reranking-service/`) + `RerankingRetriever` (`M8`), and independent FastAPI PDF ingestion service (`src/rag/api/`) + table-aware `pypdf`/`pdfplumber` extraction + Option A single-transaction background worker (`src/rag/ingestion/`, isolated `127.0.0.1:5435` DB) (`M9`, **376** root tests including **62** M9 tests + **16** isolated reranking service tests).

## Quick Verification

```bash
# Core RAG library & M1–M9 root suite
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python3 -m pytest tests/ -q
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only

# Isolated local M9 PDF ingestion stack (port 5435 DB, port 8002 API, background worker)
./scripts/start-ingestion.sh
./scripts/stop-ingestion.sh

# Independent FastAPI reranking service suite (isolated venv)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 services/reranking-service/.venv/bin/python3 -m pytest services/reranking-service/tests/ -q
```

## Documentation & Navigation

- **[docs/README.md](docs/README.md)** — Complete documentation hub (overview, tech stack, pipeline architecture, security model, repository map, setup/reproduction guide, M7/M8 evaluation summaries, and M1–M9 index).
- **[docs/STATUS.md](docs/STATUS.md)** & **[docs/CHANGELOG.md](docs/CHANGELOG.md)** — Milestone tracker, follow-up register, and engineering changelog.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[docs/DECISIONS.md](docs/DECISIONS.md)** — Implemented vs. proposed pipeline stages and accepted decisions (`D-001`–`D-004`).
- **[docs/CONTRACTS.md](docs/CONTRACTS.md)** — Authoritative Shared Team Contract (v3.0 Locked).
- **[docs/design/09-document-ingestion.md](docs/design/09-document-ingestion.md)** — Milestone M9 PDF ingestion architecture, Option A ACID worker design, FastAPI endpoints, and isolated port-`5435` setup.
- **[docs/design/08-reranking-service.md](docs/design/08-reranking-service.md)** & **[docs/experiments/08-reranking-evaluation.md](docs/experiments/08-reranking-evaluation.md)** — Milestone M8 architecture, Docker/ops guide, and empirical M7 vs. M8 comparison.
- **[docs/experiments/07-baseline-retrieval-evaluation.md](docs/experiments/07-baseline-retrieval-evaluation.md)** — Milestone M7 frozen empirical baseline report.
