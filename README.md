# RAG Knowledge Base

Individual development repository for the **RAG Knowledge Base & Evaluation** track of the Multi-Tenant B2B Customer Support AI project.

## Project Goals

- Document ingestion and preprocessing
- Metadata-preserving chunking
- Embedding generation
- Vector retrieval
- Tenant and access-level isolation
- Hybrid retrieval *(proposed M8+)*
- Retrieval evaluation
- CLI-first testing
- Optional demonstration UI *(deferred per Decision D-001)*

## Current Status

- **Completed & Approved (M1–M7):** Dataset reconnaissance (`M1`), section-aware Markdown chunking (`M2–M3`), local CPU `all-MiniLM-L6-v2` 384-d embeddings (`M4–M5`), PostgreSQL + `pgvector` SQL-prefiltered storage/retrieval with RLS (`M6`), and retrieval quality, latency, Mode A/B security evaluation, reporting, and tracked baseline artifacts (`M7`, `278/278` total repository tests passing).

## Quick Verification

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python3 -m pytest -q
.venv/bin/python3 -m src.rag.evaluation.cli --validate-only
```

## Documentation & Navigation

- **[docs/README.md](docs/README.md)** — Complete documentation hub (overview, tech stack, pipeline architecture, security model, repository map, full setup/reproduction guide, M7 summary, and M1–M7 index).
- **[docs/STATUS.md](docs/STATUS.md)** & **[docs/CHANGELOG.md](docs/CHANGELOG.md)** — Milestone tracker, follow-up register, and engineering changelog.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** & **[docs/DECISIONS.md](docs/DECISIONS.md)** — Implemented vs. proposed pipeline stages and accepted decisions (`D-001`–`D-004`).
- **[docs/CONTRACTS.md](docs/CONTRACTS.md)** — Authoritative Shared Team Contract (v3.0 Locked).
- **[docs/experiments/07-baseline-retrieval-evaluation.md](docs/experiments/07-baseline-retrieval-evaluation.md)** — Milestone M7 empirical baseline report.
