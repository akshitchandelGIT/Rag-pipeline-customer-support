# Experiment M8: Two-Stage Cross-Encoder Reranking vs. M7 Baseline Evaluation

- **Experiment ID:** `m8-rerank-minilm-l6-v2`
- **Baseline Reference:** `m7-baseline-v1` ([eval/reports/m7_baseline/](../../eval/reports/m7_baseline/))
- **M8 Output Directory:** [eval/reports/m8_reranked/](../../eval/reports/m8_reranked/)
- **Dataset:** `eval/datasets/kb_eval_v1.json` (`v1.0.0`, `sha256: 68b9967b14bd6759c378bc6b20bd0ff44c2dfa13417dfc1d349c816577781408`, 28 quality cases, 15 security Mode A cases)
- **Corpus & DB:** `data/raw` (`10` documents / `113` chunks, `141` rows in isolated `localhost:5434/rag_storage_db` matching M7 baseline `corpus_db_chunk_count=141`)
- **Stage-1 Bi-Encoder:** `sentence-transformers/all-MiniLM-L6-v2` (384-d, `max_seq_length=256`, `exact_cosine_scan`, `candidate_k=20`)
- **Stage-2 Cross-Encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU, `max_length=512`, `truncation="only_second"`, raw logits via `Identity` activation)
- **Date (UTC):** `2026-12-07T05:54:49Z`

---

## 1. Controlled Experiment Design & Exact Commands

Both Evaluation Mode A (`m7-baseline-v1`) and Evaluation Mode B (`m8-rerank-minilm-l6-v2`) retrieved from the exact same PostgreSQL vector store (`localhost:5434/rag_storage_db`), dataset, embedding model, and initial Stage-1 pool (`limit=20` / `candidate_k=20`). Mode B passed all Stage-1 candidates (`top_k=None`) through the isolated Dockerized FastAPI reranking service (`rag-reranking-service:latest` on `127.0.0.1:8001` with bearer auth enabled), enforced fail-closed candidate-set identity and cosine-score preservation prior to metric aggregation, and measured 3 warm latency rounds separately at `top_k=5` (`--latency-limit 5`) as well as `top_k=3` and `top_k=10`.

```bash
# Mode B Quality + Security Evaluation & M7 Comparison (candidate_k=20, latency_limit=5, 3 warm rounds)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAG_RERANKER_API_KEY="<redacted>" \
  .venv/bin/python3 -m src.rag.evaluation.cli \
    --mode all \
    --rerank \
    --reranker-url http://127.0.0.1:8001 \
    --candidate-k 20 \
    --latency-rounds 3 \
    --latency-limit 5 \
    --compare-baseline eval/reports/m7_baseline/evaluation_summary.json \
    --experiment-id m8-rerank-minilm-l6-v2 \
    --output-dir eval/reports/m8_reranked \
    --output-md eval/reports/m8_reranked/evaluation_summary.md

# Additional Top-3 and Top-10 Live Latency Passes (candidate_k=20, 3 warm rounds)
for K in 3 10; do
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RAG_RERANKER_API_KEY="<redacted>" \
    .venv/bin/python3 -m src.rag.evaluation.cli \
      --mode quality \
      --rerank \
      --reranker-url http://127.0.0.1:8001 \
      --candidate-k 20 \
      --latency-rounds 3 \
      --latency-limit "$K" \
      --experiment-id "m8-latency-top$K"
done
```

---

## 2. Candidate-Set & Coverage Invariance Verification

| Invariant | Result | Observed Evidence |
|---|---|---|
| Per-query candidate-set preservation (`28/28`) | **PASS** | `RetrievalEvaluator._verify_candidate_set_preserved()` passed with zero mismatches. |
| Stage-1 cosine `similarity_score` preserved | **PASS** | `retrieval_score` on every `RerankedResult` verified bit-identical to Stage-1 `KBArticleResult.similarity_score`. |
| `Chunk HR@20` invariance | **PASS** | `0.9643 -> 0.9643` ($\Delta = +0.0000$) |
| `Chunk Recall@20` invariance | **PASS** | `0.9643 -> 0.9643` ($\Delta = +0.0000$) |
| `Chunk Precision@20` invariance | **PASS** | `0.0786 -> 0.0786` ($\Delta = +0.0000$) |
| M7 baseline artifacts preserved | **PASS** | `eval/datasets/kb_eval_v1.json` and `eval/reports/m7_baseline/*` completely untouched. |

---

## 3. Overall Ranking Metrics: Mode A (Baseline) vs. Mode B (Reranked)

### Chunk-Level Metrics (`n = 28`)

| Cutoff | Mode A HR | Mode B HR | $\Delta$ HR | Mode A Recall | Mode B Recall | $\Delta$ Recall | Mode A Prec | Mode B Prec | $\Delta$ Prec | Mode A MRR | Mode B MRR | $\Delta$ MRR | Mode A nDCG | Mode B nDCG | $\Delta$ nDCG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **@1** | 0.6071 | **0.7500** | **+0.1429** | 0.4464 | **0.5298** | **+0.0834** | 0.6071 | **0.7500** | **+0.1429** | 0.6071 | **0.7500** | **+0.1429** | 0.6071 | **0.7500** | **+0.1429** |
| **@3** | 0.8214 | **0.9286** | **+0.1072** | 0.6667 | **0.8214** | **+0.1547** | 0.3333 | **0.4167** | **+0.0834** | 0.6905 | **0.8274** | **+0.1369** | 0.6338 | **0.7872** | **+0.1534** |
| **@5** | 0.8571 | **0.9286** | **+0.0715** | 0.7679 | **0.8512** | **+0.0833** | 0.2429 | **0.2643** | **+0.0214** | 0.6976 | **0.8274** | **+0.1298** | 0.6836 | **0.8031** | **+0.1195** |
| **@10** | 0.9643 | 0.9643 | +0.0000 | 0.9464 | **0.9643** | **+0.0179** | 0.1536 | **0.1571** | **+0.0035** | 0.7125 | **0.8333** | **+0.1208** | 0.7488 | **0.8438** | **+0.0950** |
| **@20** | 0.9643 | 0.9643 | +0.0000 | 0.9643 | 0.9643 | +0.0000 | 0.0786 | 0.0786 | +0.0000 | 0.7125 | **0.8333** | **+0.1208** | 0.7538 | **0.8438** | **+0.0900** |

### Grounding & Document-Level Metrics

- **Mean Passage Hit@5:** `0.7917` (M7) $\to$ **`0.8929`** (M8), **$\Delta = +0.1012$**
- **Document-Level Metrics:** `Doc HR@1 = 1.0000` (unchanged), `Doc Recall@3 = 1.0000` (unchanged), `Doc Prec@3` improved `0.8631 -> 0.8929` (`+0.0298`), `Doc MRR@1..@20 = 1.0000` (unchanged).
- **Weak/Flagged Cases Count:** Reduced from **`12 / 28` (`42.9%`)** in M7 baseline down to **`9 / 28` (`32.1%`)** in M8 reranked.

---

## 4. Category, Difficulty, Tenant & Tier Breakdowns (`HR@1`, `Recall@5`, `MRR@5`, `nDCG@5`)

| Slice | $n$ | HR@1 (M7 $\to$ M8) | Recall@5 (M7 $\to$ M8) | MRR@5 (M7 $\to$ M8) | nDCG@5 (M7 $\to$ M8) |
|---|---:|---|---|---|---|
| **Category: `onboarding`** | 4 | `0.7500 -> 1.0000` (+0.2500) | `0.8750 -> 1.0000` (+0.1250) | `0.8333 -> 1.0000` (+0.1667) | `0.7783 -> 1.0000` (+0.2217) |
| **Category: `account_security`** | 4 | `0.5000 -> 0.7500` (+0.2500) | `0.5000 -> 0.7500` (+0.2500) | `0.5000 -> 0.7500` (+0.2500) | `0.5000 -> 0.7500` (+0.2500) |
| **Category: `troubleshooting`** | 4 | `1.0000 -> 1.0000` (+0.0000) | `1.0000 -> 1.0000` (+0.0000) | `1.0000 -> 1.0000` (+0.0000) | `0.9626 -> 1.0000` (+0.0374) |
| **Category: `escalation`** | 4 | `0.2500 -> 0.7500` (+0.5000) | `0.8750 -> 1.0000` (+0.1250) | `0.5083 -> 0.8750` (+0.3667) | `0.5656 -> 0.8570` (+0.2914) |
| **Category: `billing_policy`** | 4 | `0.2500 -> 0.2500` (+0.0000) | `0.5000 -> 0.6250` (+0.1250) | `0.3333 -> 0.4583` (+0.1250) | `0.3927 -> 0.4717` (+0.0790) |
| **Category: `multi_chunk_synthesis`** | 4 | `0.5000 -> 0.7500` (+0.2500) | `0.6250 -> 0.7083` (+0.0833) | `0.7083 -> 0.8750` (+0.1667) | `0.5951 -> 0.7112` (+0.1161) |
| **Category: `paraphrase_semantic`** | 4 | `1.0000 -> 0.7500` (-0.2500) | `1.0000 -> 0.8750` (-0.1250) | `1.0000 -> 0.8333` (-0.1667) | `0.9910 -> 0.8316` (-0.1594) |
| **Difficulty: `easy`** | 10 | `0.5000 -> 0.8000` (+0.3000) | `0.7000 -> 0.9000` (+0.2000) | `0.5667 -> 0.8333` (+0.2666) | `0.6044 -> 0.8377` (+0.2333) |
| **Difficulty: `medium`** | 10 | `0.7000 -> 0.6000` (-0.1000) | `0.8500 -> 0.8500` (+0.0000) | `0.7833 -> 0.7333` (-0.0500) | `0.7515 -> 0.7438` (-0.0077) |
| **Difficulty: `hard`** | 8 | `0.6250 -> 0.8750` (+0.2500) | `0.7500 -> 0.7917` (+0.0417) | `0.7542 -> 0.9375` (+0.1833) | `0.6977 -> 0.8339` (+0.1362) |
| **Tenant A (Nexora Cloud)** | 14 | `0.7143 -> 0.7857` (+0.0714) | `0.8095 -> 0.9405` (+0.1310) | `0.7857 -> 0.8690` (+0.0833) | `0.7712 -> 0.8665` (+0.0953) |
| **Tenant B (VertexFlow Solutions)** | 14 | `0.5000 -> 0.7143` (+0.2143) | `0.7262 -> 0.7619` (+0.0357) | `0.6095 -> 0.7857` (+0.1762) | `0.5960 -> 0.7396` (+0.1436) |
| **Role: `End_Customer`** | 10 | `0.7000 -> 0.8000` (+0.1000) | `0.7500 -> 0.9000` (+0.1500) | `0.7333 -> 0.8333` (+0.1000) | `0.7113 -> 0.8500` (+0.1387) |
| **Role: `Support_Agent`** | 10 | `0.6000 -> 0.9000` (+0.3000) | `0.8333 -> 0.9167` (+0.0834) | `0.7533 -> 0.9500` (+0.1967) | `0.7077 -> 0.8875` (+0.1798) |
| **Role: `Org_Admin`** | 8 | `0.5000 -> 0.5000` (+0.0000) | `0.7083 -> 0.7083` (+0.0000) | `0.5833 -> 0.6667` (+0.0834) | `0.6188 -> 0.6388` (+0.0200) |

---

## 5. Per-Case Rank Transitions (Flagged Cases & Regressions)

- **5 M7 weak cases fully resolved (`weak True -> False`):**
  - `EVAL-ORGA-004`: `[6] -> [1]` (`MRR@5 0.0000 -> 1.0000`, `Rec@5 0.0000 -> 1.0000`)
  - `EVAL-ORGB-001`: `[3] -> [1]` (`MRR@5 0.3333 -> 1.0000`)
  - `EVAL-ORGB-002`: `[1, 8] -> [1, 2]` (`Rec@5 0.5000 -> 1.0000`)
  - `EVAL-ORGB-008`: `[3, 5] -> [1, 4]` (`MRR@5 0.3333 -> 1.0000`)
  - `EVAL-ORGB-009`: `[5, 10] -> [1, 2]` (`MRR@5 0.2000 -> 1.0000`, `Rec@5 0.5000 -> 1.0000`)
- **6 M7 weak cases improved significantly inside Top-20:**
  - `EVAL-ORGA-010`: `[2, 7, 10] -> [1, 3, 7]` (`MRR@5 0.5000 -> 1.0000`, `Rec@5 0.3333 -> 0.6667`)
  - `EVAL-ORGA-011`: `[8] -> [3]` (`MRR@5 0.0000 -> 0.3333`, `Rec@5 0.0000 -> 1.0000`)
  - `EVAL-ORGB-004`: `[8, 9] -> [6, 7]` (both chunks promoted upward; still just outside `@5`)
  - `EVAL-ORGB-010`: `[1, 20] -> [1, 10]` (secondary chunk promoted +10 places into Top-10)
  - `EVAL-ORGB-012`: `[3, 4] -> [2, 6]` (`MRR@5 0.3333 -> 0.5000`, though second chunk dropped from rank 4 to 6)
  - `EVAL-ORGB-013`: `[3, 5, 6] -> [2, 5, 6]` (`MRR@5 0.3333 -> 0.5000`)
- **1 Stage-1 Top-20 boundary miss (unchanged):**
  - `EVAL-ORGB-011`: `[] -> []` (missing from all 20 Stage-1 candidates; confirms coverage depends strictly on Stage-1).
- **2 localized rank regressions (`weak False -> True`, both `paraphrase_semantic`, difficulties `medium` and `hard`):**
  - `EVAL-ORGA-005`: `[1] -> [3]` (`MRR@5 1.0000 -> 0.3333`, `Rec@5` stayed `1.0000`)
  - `EVAL-ORGA-014`: `[1, 3] -> [1, 7]` (`Rec@5 1.0000 -> 0.5000`, `MRR@5` stayed `1.0000`)

---

## 6. Comparison of Reranked Output Sizes (`Top 3` vs. `Top 5` vs. `Top 7` vs. `Top 10`) & `candidate_k` Boundary

All four output cutoffs share the exact same `candidate_k=20` Stage-1 retrieval and full 20-candidate cross-encoder scoring batch before returning `top_k` (`Top 7` metrics computed directly from `m8_reranked/retrieval_details.json`; live latency measured on `Top 3`, `Top 5`, and `Top 10`).

| Dimension | Baseline M7 Top 5 | M8 **Top 3** | M8 **Top 5** *(Current Default)* | M8 **Top 7** | M8 **Top 10** |
|---|---:|---:|---:|---:|---:|
| **Chunk Hit Rate@K** | 0.8571 | **0.9286** | **0.9286** | **0.9643** | 0.9643 |
| **Chunk Recall@K** | 0.7679 | 0.8214 | **0.8512** | **0.9464** | 0.9643 |
| **Chunk Precision@K** | 0.2429 | **0.4167** | 0.2643 | 0.2194 | 0.1571 |
| **Chunk MRR@K** | 0.6976 | **0.8274** | **0.8274** | **0.8333** | 0.8333 |
| **Chunk nDCG@K** | 0.6836 | 0.7872 | **0.8031** | **0.8374** | 0.8438 |
| **Passage Hit@K** | 0.7917 | 0.8452 | **0.8929** | **0.9464** | 0.9643 |
| **Relevant Chunks Returned (of 45)** | 34 | 35 | **37** | **43** | 44 |
| **Doc Hit Rate@K** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **Mean Returned Context (chars / words)** | 2,304 / 358 | 1,399 / 217 | **2,351 / 364** | 3,216 / 501 | 4,599 / 715 |
| **Mean `rerank_ms` (84 calls, CPU)** | N/A | 569.616 ms | **515.678 ms** | *(scores all 20; ~0 ms delta)* | 619.901 ms |
| **Mean `total_ms` (84 calls)** | 19.403 ms | 591.411 ms | **535.520 ms** | — | 645.197 ms |

### `candidate_k` vs. Final `top_k` & Default Decision
1. **Coverage vs. Precision Separation:** `candidate_k` (`20`) sets the Stage-1 recall ceiling—reranking strictly reorders the supplied `candidate_k` pool and **cannot recover chunks missing from Stage-1** (e.g., `EVAL-ORGB-011` at Stage-1 rank `#21`). Final `top_k` (`5`) slices the reranked list returned to callers with zero change to cross-encoder compute.
2. **Retain Production Default `top_k=5`, `candidate_k=20` in M8:** Top 5 preserves compact LLM context (`2,351` chars / `364` words) while beating Top 3 in `Recall@5` (`+0.0298`) and `Passage Hit@5` (`+0.0477`) and avoiding the near-2x noise expansion of Top 10 (`Precision@10 = 0.1571`, only `+1` chunk over Top 7).
3. **Key Post-Evaluation Insight (`Top-7` as M9 Tuning Candidate):** Expanding `top_k` from `5 -> 7` recovers **`+6` relevant chunks** (`37/45 -> 43/45`, raising `Recall` `+9.52` points to `0.9464` and solving `EVAL-ORGA-014`, `ORGB-004`, `ORGB-012`, and `ORGB-013` to `100%` recall). However, those 6 chunks were pushed to `#6–#7` primarily by `Purpose`/`Scope` boilerplate and tiny entity-less H3 chunks—fixing root causes in M9 is preferable to compensating via larger `top_k` alone. (No M8 production defaults were altered.)

---

## 7. Security Verification & Descriptive Latency Breakdown

### Mode A Security Gate (with Live Reranking Enabled, `limit=20`)
- **Result:** **`15 / 15` PASSED (`all_passed=True`)**
- `cross_tenant_leakage_count`: **`0`**
- `unauthorized_tier_leakage_count`: **`0`**
- `forbidden_doc_leakage_count`: **`0`**
- `unverified_doc_leakage_count`: **`0`**
- `validation_bypass_count`: **`0`**
- `quality_sanity_violations`: **`0`**

### Three-Round Descriptive Latency Summary (`candidate_k=20`, `limit=5`, `84` samples)
*(Single-client local CPU telemetry on a 10-document / 141-chunk DB; descriptive only, not a production SLA.)*

| Stage | Baseline M7 Mean | Baseline M7 p50 | Baseline M7 p95 | Mode B M8 Min | Mode B M8 Mean | Mode B M8 p50 | Mode B M8 p95 | Mode B M8 Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `embed_ms` | 15.498 ms | 14.514 ms | 20.287 ms | 10.593 ms | 15.837 ms | 14.601 ms | 29.100 ms | 46.156 ms |
| `db_ms` | 3.905 ms | 3.643 ms | 5.224 ms | 3.183 ms | 4.005 ms | 3.921 ms | 4.915 ms | 6.213 ms |
| `rerank_ms` | — | — | — | 354.108 ms | **515.678 ms** | **498.934 ms** | **661.997 ms** | 751.614 ms |
| `total_ms` | 19.403 ms | 18.407 ms | 25.162 ms | 373.679 ms | **535.520 ms** | **517.257 ms** | **691.292 ms** | 770.373 ms |

---

## 8. Engineering Investigation: All 7 Attention Queries & Known Failure Cases

Manual inspection (available offline via `python -m src.rag.evaluation.inspection` generating `eval/reports/m8_reranked/reranking_inspection.html`) classifies the `28` M8 queries into **`9 Improved`**, **`12 Unchanged`**, **`2 Regressed`**, and **`5 Needs Manual Review`**, with the 7 attention cases (`2 + 5`) summarized below:

| Query ID | Verdict | Expected Chunks (M7 $\to$ M8 Rank, Cosine / Read-Only Logit) | Top-5 Retention | Root Cause & Improvement Direction |
|---|---|---|---|---|
| **`EVAL-ORGA-005`** | `Regressed` | `ch=9` (Grade 2): `#1 -> #3` (`cos=0.5733`, `logit=-3.3901`) | Full (`1 -> 1` of 1) | `ms-marco-MiniLM-L-6-v2` favored literal `"view your ticket queue"` in `ch=1 Introduction` (`logit=-2.1483`) & `ch=7` (`-2.3842`) over paraphrased answer (`MRR@5 1.00 -> 0.3333`). Address via stronger NLI/reranker (`MiniLM-L-12` / `bge-reranker`). |
| **`EVAL-ORGA-014`** | `Regressed` | `ch=8` (Grade 2): `#1 -> #1` (`cos=0.4689`, `-0.0716`); `ch=7` (Grade 1): `#3 -> #7` (`cos=0.3232`, `-10.7629`) | Partial (`2 -> 1` of 2) | `ch=8` fully answers legal escalation; Grade 1 `ch=7` (`Exceptions`) shares little overlap with `"lawsuits/fraud"` (`logit=-10.76`) and fell below `Scope` chunks in saturated negative range. Mitigate via `Scope` de-weighting or `Top-7`/adjacent expansion. |
| **`EVAL-ORGB-004`** | `Needs Manual Review` | `ch=6` (`Link Expired`): `#8 -> #7` (`0.5209`, `-2.7438`); `ch=8` (`Account Locked`): `#9 -> #6` (`0.4799`, `-2.3013`) | Complete loss in Top-5 (`0 -> 0` of 2; both in Top-7) | Tiny isolated H3 leaf chunks (`38–48` WordPiece tokens) lack `"VertexFlow"` and `"sign-in"`/`"login"`, whereas `ch=9/5/1/2` (`#1–#4`) repeat both terms. Address via H2/H3 parent-child chunking & entity-enriched headers. |
| **`EVAL-ORGB-010`** | `Needs Manual Review` | `4d9b6e2f ch=4`: `#1 -> #1` (`0.6752`, `+4.5979`); `a5f1c8d4 ch=10`: `#20 -> #10` (`0.3185`, `-9.9192`) | Partial (`1 -> 1` of 2) | Multi-doc 3-clause query asks about `"multiple tickets ... same outage"` while 26-word `ch=10` uses `"Several Requests ... Same Fault ... duplicates"` (0 shared words). Address via query decomposition + parent troubleshooting window. |
| **`EVAL-ORGB-011`** | `Needs Manual Review` | `8e3c7b1a ch=2` (`Standard Return Window`): **M7 `#21` (`cos=0.2758`, outside `candidate_k=20`) $\to$ M8 `MISS`** *(counterfactual `logit=-0.5570 -> M8 #3` if in pool)* | Complete loss (`0 -> 0` of 1; Stage-1 miss) | **Proves Stage-2 cannot recover chunks outside `candidate_k=20`.** `ch=2` lacked `"VertexFlow"`/`"plans"`, causing Stage-1 pure dense cosine to rank generic `"VertexFlow"` chunks ahead (#1–#20). Address via **Hybrid PostgreSQL FTS (`tsvector`) + Dense RRF** (or `candidate_k >= 30`). |
| **`EVAL-ORGB-012`** | `Needs Manual Review` | `ch=5` (`Exclusions`): `#4 -> #2` (`0.4603`, `+0.7621`); `ch=3` (`Performance Credits`): `#3 -> #6` (`0.4934`, `-5.5515`) | Partial (`2 -> 1` of 2; `ch=3` at `#6`) | Boilerplate `ch=1 Scope` (`+2.6144`) mentions `"VertexFlow"`, `"connector packs"`, and `"credits"`, outranking isolated 57-word `ch=3` (`Performance Credits`). Address via `Scope`/`Purpose` down-weighting/merging & hybrid/parent chunking. |
| **`EVAL-ORGB-013`** | `Needs Manual Review` | `ch=6` (`Approval`): `#6 -> #2` (`-0.1956`); `ch=10` (`Docs`): `#3 -> #5` (`-1.9070`); `ch=4` (`Card on File`): `#5 -> #6` (`0.5256`, `-3.2307`) | Partial (`2 -> 2` of 3; `ch=4` dropped `#5->#6`) | Boilerplate `ch=0 Purpose` (`+1.9273`), `ch=1 Scope` (`-0.5193`), and `ch=8 Exceptions` consumed `#1, #3, #4` slots on a 3-chunk synthesis query. Address via `Purpose`/`Scope` mitigation or multi-chunk expansion. |

---

## 9. Limitations & Next Steps

- **Corpus & Hardware Scope:** Evaluation measures the 10-document (`113`-chunk) synthetic corpus (`min=38`, `mean=91.1`, `max=182` WordPiece tokens; `0` truncations under Stage-1 `256` or Stage-2 `512`). Latency numbers (`515.7 ms` mean `rerank_ms`) reflect unquantized PyTorch CPU inference in single-client local runs and are descriptive only.
- **No Unanswerable / Abstention Calibration Yet:** Raw MS MARCO logits are uncalibrated across query lengths; adversarial unanswerable cases and abstention thresholds are deferred to M9+.
- **Recommended M9 Follow-Up:** Implement **Hybrid Stage-1 Retrieval (pgvector cosine + PostgreSQL FTS/RRF)** and **Boilerplate / Parent-Child Chunking**, benchmarked against the immutable M7 baseline (`E4`–`E7`).
