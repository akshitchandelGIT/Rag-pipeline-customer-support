# Experiment 4: Internal `CrossEncoderRerankerClient` Latency Optimization

**Date:** 2026-12-14  
**Branch:** `feature/retrieval-chunking-optimization`  
**Isolated Test DB:** `127.0.0.1:5436` (`rag_fts_test_db`, `rag_fts_m7_db`, `rag_fts_m10_db`, PostgreSQL `default_transaction_read_only=on`) — ports `5434` (M7) and `5435` (M9/M10) left completely untouched; Exp 1–3 reports and frozen datasets preserved  
**Stage-1 Retrieval Configuration (Fixed from Exp 2 & Exp 3):** RRF (`k_rrf = 20`, `1:1`) at primary **`candidate_k = 15`** (`evaluated_cutoffs = [1, 3, 5, 10]`) and comparison **`candidate_k = 20`** (`evaluated_cutoffs = [1, 3, 5, 10, 20]`)  
**Evaluation Runner:** [scripts/run_exp4_reranker_optimization.py](../../scripts/run_exp4_reranker_optimization.py)  
**Test Suite:** [tests/test_exp4_reranker_optimization.py](../../tests/test_exp4_reranker_optimization.py) (`5/5` passed)  
**Summary JSON:** [eval/reports/exp4_reranker_optimization/exp4_reranker_summary.json](../../eval/reports/exp4_reranker_optimization/exp4_reranker_summary.json)

---

## 1. Optimization Changes

1. **Duplicate Tokenization Elimination ([src/rag/reranking/client.py](../../src/rag/reranking/client.py)):**
   - Previously, `CrossEncoderRerankerClient._score_pairs()` tokenized `query` once, `contents` once for budget validation, and then re-tokenized `([query] * B, batch_contents)` on every mini-batch.
   - Now, `_can_build_pretokenized_batch()` verifies exact `[CLS] q [SEP] c [SEP]` right-padded compatibility (`num_special_tokens_to_add(pair=True) == 3`), and `_build_pretokenized_pair_batch()` constructs `(input_ids, token_type_ids, attention_mask)` tensors directly from the single-pass `query_ids` and `cand_ids_list` (truncated cleanly at `max_cand_tokens = max_length - 3 - query_len`).
   - Verified 100% bit-for-bit tensor equality (`torch.equal`) with `tokenizer(queries, contents, padding=True, truncation="only_second", max_length=512, return_tensors="pt")` while preserving fallback to standard `tokenizer(...)` pair encoding for non-BERT tokenizers and test doubles.
2. **Length-Bucketed Mini-Batching Preserving Order ([src/rag/reranking/client.py](../../src/rag/reranking/client.py), [src/rag/reranking/models.py](../../src/rag/reranking/models.py)):**
   - Added `length_bucket_batching: bool = True` (`RAG_RERANKER_LENGTH_BUCKET_BATCHING`) to `RerankerConfig`.
   - When `n_items > batch_size`, candidates are sorted deterministically by `(len(cand_ids), orig_idx)` before mini-batching so short passages do not inherit padding from outlier long chunks; raw logits are scattered back to original `candidate_index` slots before deterministic `(-rerank_score, orig_idx)` sorting.
3. **Batch Size & CPU Threading Safety (No Global Thread Mutation):**
   - Benchmarked `batch_size ∈ {32, 16, 8}` (preserving `DEFAULT_RERANKER_BATCH_SIZE = 32` for Stage 6C default compatibility while recommending `batch_size = 8` on CPU).
   - Benchmarked PyTorch CPU intra-op threads `{1, 2, 4, 8}` in isolated subprocesses; avoided calling global `torch.set_num_threads()` inside `CrossEncoderRerankerClient` so concurrent callers (`SentenceTransformerEmbeddingClient`) are never mutated.
4. **Optional Dynamic INT8 Quantization (Opt-In, Default `False`):**
   - Added `dynamic_quantization: bool = False` (`RAG_RERANKER_DYNAMIC_QUANTIZATION`) to `RerankerConfig` (fail-closed `RerankerConfigError` on CUDA).
   - When enabled, `load_model()` applies `torch.ao.quantization.quantize_dynamic(ce.model, {torch.nn.Linear}, dtype=torch.qint8)`, runs `ce.model.eval()`, collects replaced weights (`gc.collect()`), and exposes `client.is_quantized`.

---

## 2. Before / After Benchmark Results (`READ ONLY` on `127.0.0.1:5436`)

### 2.1 M7 (`eval/datasets/kb_eval_v1.json`, `28` queries / `15` security checks, RRF `k_rrf=20, 1:1`)

| `candidate_k` | Variant | HR@1 | HR@5 | Rec@5 | MRR@5 | nDCG@5 | Pass@5 | `rerank_ms` (mean / p50 / p95) | `total_ms` (mean / p50 / p95) | Mean / Max Logit Δ | Top-1 / Top-5 Swaps | Sec |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15`** | `baseline_fp32_bs32` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `522.27 / 506.60 / 763.54` | `553.89 / 544.44 / 804.82` | `0.000000 / 0.000000` | `0 / 0` | `15/15` |
| `15` | `opt_fp32_bs32` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `372.42 / 377.46 / 476.12` | `399.45 / 403.10 / 510.88` | `0.000000 / 0.000000` | `0 / 0` | `15/15` |
| `15` | `opt_fp32_bs16` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `434.69 / 418.32 / 619.69` | `464.19 / 449.77 / 656.81` | `0.000000 / 0.000000` | `0 / 0` | `15/15` |
| **`15`** | **`opt_fp32_bs8`** | **`0.7143`** | **`0.9643`** | **`0.8869`** | **`0.8214`** | **`0.8115`** | **`0.9286`** | **`340.23 / 325.08 / 464.00`** | **`368.81 / 353.87 / 494.14`** | `0.000000 / 0.000003` | **`0 / 0`** | `15/15` |
| `15` | `opt_int8_bs8` *(opt)* | `0.7143` | `0.9643` | `0.8869` | `0.8125` | `0.8087` | `0.9286` | `265.65 / 254.73 / 354.07` | `293.01 / 283.66 / 384.00` | `0.281083 / 1.607294` | `2 / 18` | `15/15` |
| **`20`** | `baseline_fp32_bs32` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `847.36 / 860.96 / 1027.39` | `884.94 / 892.37 / 1076.60` | `0.000000 / 0.000000` | `0 / 0` | `15/15` |
| `20` | `opt_fp32_bs32` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `574.80 / 539.43 / 806.21` | `604.01 / 569.46 / 859.70` | `0.000000 / 0.000000` | `0 / 0` | `15/15` |
| `20` | `opt_fp32_bs16` | `0.7143` | `0.9643` | `0.8869` | `0.8214` | `0.8115` | `0.9286` | `458.24 / 429.05 / 653.74` | `486.36 / 459.21 / 685.20` | `0.000000 / 0.000003` | `0 / 0` | `15/15` |
| **`20`** | **`opt_fp32_bs8`** | **`0.7143`** | **`0.9643`** | **`0.8869`** | **`0.8214`** | **`0.8115`** | **`0.9286`** | **`406.54 / 382.40 / 549.14`** | **`434.29 / 411.29 / 577.23`** | `0.000000 / 0.000003` | **`0 / 0`** | `15/15` |
| `20` | `opt_int8_bs8` *(opt)* | `0.7143` | `0.9643` | `0.8869` | `0.8125` | `0.8028` | `0.9286` | `401.07 / 403.35 / 500.77` | `433.46 / 436.25 / 545.19` | `0.255233 / 1.358368` | `0 / 20` | `15/15` |

### 2.2 M10 (`eval/datasets/m9_pdf_eval_v1.json`, `22` queries / `14` security checks, RRF `k_rrf=20, 1:1`)

| `candidate_k` | Variant | HR@1 | HR@5 | Rec@5 | Rec@10 | MRR@5 | nDCG@5 | Pass@5 | `rerank_ms` (mean / p50 / p95) | `total_ms` (mean / p50 / p95) | Mean / Max Logit Δ | Top-1 / Top-5 Swaps | Sec |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`15`** | `baseline_fp32_bs32` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `459.99 / 439.18 / 588.78` | `486.43 / 468.60 / 611.55` | `0.000000 / 0.000000` | `0 / 0` | `14/14` |
| `15` | `opt_fp32_bs32` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `468.30 / 454.13 / 647.84` | `496.38 / 482.50 / 687.85` | `0.000000 / 0.000000` | `0 / 0` | `14/14` |
| `15` | `opt_fp32_bs16` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `444.25 / 444.13 / 567.82` | `470.21 / 469.76 / 597.32` | `0.000000 / 0.000000` | `0 / 0` | `14/14` |
| **`15`** | **`opt_fp32_bs8`** | **`0.9545`** | **`1.0000`** | **`0.9773`** | **`1.0000`** | **`0.9773`** | **`0.9518`** | **`0.9848`** | **`377.19 / 368.10 / 503.45`** | **`404.36 / 395.16 / 531.60`** | `0.000000 / 0.000002` | **`0 / 0`** | `14/14` |
| `15` | `opt_int8_bs8` *(opt)* | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9377` | `0.9848` | `325.18 / 308.46 / 455.31` | `353.78 / 338.26 / 486.28` | `0.292887 / 1.850811` | `2 / 9` | `14/14` |
| **`20`** | `baseline_fp32_bs32` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `568.27 / 561.35 / 748.20` | `595.80 / 589.93 / 773.18` | `0.000000 / 0.000000` | `0 / 0` | `14/14` |
| `20` | `opt_fp32_bs32` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `563.37 / 567.88 / 705.27` | `590.27 / 595.59 / 733.71` | `0.000000 / 0.000000` | `0 / 0` | `14/14` |
| `20` | `opt_fp32_bs16` | `0.9545` | `1.0000` | `0.9773` | `1.0000` | `0.9773` | `0.9518` | `0.9848` | `616.49 / 585.62 / 866.79` | `645.01 / 612.05 / 893.23` | `0.000000 / 0.000003` | `0 / 0` | `14/14` |
| **`20`** | **`opt_fp32_bs8`** | **`0.9545`** | **`1.0000`** | **`0.9773`** | **`1.0000`** | **`0.9773`** | **`0.9518`** | **`0.9848`** | **`463.39 / 468.73 / 625.85`** | **`490.98 / 496.23 / 655.48`** | `0.000000 / 0.000003` | **`0 / 0`** | `14/14` |
| `20` | `opt_int8_bs8` *(opt)* | `0.9545` | `1.0000` | `0.9773` | `0.9773` | `0.9773` | `0.9377` | `0.9848` | `385.04 / 376.82 / 530.26` | `413.81 / 403.35 / 565.38` | `0.274213 / 1.850811` | `1 / 11` | `14/14` |

*(Note: All M7 `k=20` variants achieved `HR@20 = 1.0000` and `Rec@20 = 0.9821`; all M10 `k=20` variants achieved `HR@20 = 1.0000` and `Rec@20 = 1.0000`.)*

---

## 3. CPU Threads & Process RSS Memory

- **Subprocess CPU Thread Sweep (`M10`, `k=15`, `batch_size=8`, `length_bucket_batching=True`, `8` vCPUs / `4` physical cores):**
  - `threads=1`: `mean=1169.13 ms`, `p50=1197.62 ms`, `p95=1405.81 ms`
  - `threads=2`: `mean=601.41 ms`, `p50=607.94 ms`, `p95=706.51 ms`
  - **`threads=4` (PyTorch process default):** **`mean=360.41 ms`, `p50=366.34 ms`, `p95=454.33 ms`** *(optimal)*
  - `threads=8` *(hyperthreading oversubscription)*: `mean=446.80 ms`, `p50=414.05 ms`, `p95=764.31 ms` (`+68.2%` p95 regression)
- **Process RSS Memory (`VmRSS` before/after `load_model()`):**
  - `baseline_fp32_bs32`: `395.29 -> 448.43 MB` (`+53.14 MB`)
  - `opt_fp32_bs8`: `640.10 -> 681.62 MB` (`+41.52 MB`)
  - `opt_int8_bs8`: `640.86 -> 694.97 MB` (`+54.11 MB` delta when quantizing in-process)

---

## 4. Conclusions, Recommended Settings & Remaining Trade-Offs

- **Recommended Production Configuration (`FP32` Lossless Path):**
  - **`batch_size = 8`** (`RAG_RERANKER_BATCH_SIZE=8`), **`length_bucket_batching = True`** (default on), **`dynamic_quantization = False`** (default off), keeping default `4` CPU threads (`OMP_NUM_THREADS`/`MKL_NUM_THREADS` unset or `4`, never mutated globally at runtime).
  - Delivers **`-35.8%` M7 `rerank_p50` (`506.60 -> 325.08 ms`) / `-39.2%` `p95`** and **`-16.2%` M10 `rerank_p50` (`439.18 -> 368.10 ms`) / `-14.5%` `p95`** at `k=15` (and **`-55.6%` M7 / `-16.5%` M10 `rerank_p50`** at `k=20`), with **`0` Top-1/Top-5 rank changes** (`max_abs_logit_diff <= 3e-6`) and exact quality preservation.
- **Why Dynamic INT8 Remains Opt-In Only (`default=False`):**
  - While `opt_int8_bs8` cuts another `~14–22%` CPU latency (`254.73 ms` p50 on M7, `308.46 ms` p50 on M10 at `k=15`), it causes significant logit drift (`max 1.851`), `5` Top-1 swaps across the 100 query evaluations, `58` Top-5 ordering changes, measurable quality drops (`M7 MRR@5 0.8214 -> 0.8125`, `M10 nDCG@5 0.9518 -> 0.9377`, `M10 k=20 Rec@10 1.0000 -> 0.9773`), and higher RSS delta (`+54.11 MB` vs `+41.52 MB`).
- **Remaining Trade-Off:** Even after lossless tokenization and length-bucket optimizations, CPU FP32 transformer forward passes still account for `~98%` of Stage-2 latency (`~340–377 ms` mean at `k=15`); breaking below `~200 ms` without ranking drift requires ONNX Runtime/OpenVINO export, Distil/Tiny cross-encoder distillation, or GPU execution rather than PyTorch dynamic INT8 quantization.
