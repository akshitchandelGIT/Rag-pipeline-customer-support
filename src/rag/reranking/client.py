"""Base reranker contract, authoritative reconstruction, mock client, and internal CrossEncoder client."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
import gc
import logging
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import uuid

try:
    import torch
    from sentence_transformers import CrossEncoder

    HAS_CROSS_ENCODER = True
except ImportError:
    torch = None
    CrossEncoder = None
    HAS_CROSS_ENCODER = False

from src.rag.reranking.exceptions import (
    RerankerConfigError,
    RerankerError,
    RerankerInferenceError,
    RerankerResponseError,
    RerankerTimeoutError,
    RerankerUnavailableError,
    RerankerValidationError,
)
from src.rag.reranking.models import (
    RerankBatchResult,
    RerankedResult,
    RerankerConfig,
    RerankItemScore,
)
from src.rag.storage.models import KBArticleResult

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_VALID_MOCK_MODES = frozenset({"token_overlap", "reverse", "identity"})


# -----------------------------------------------------------------------------
# Shared Validation, Reconstruction & Fallback Helpers (SPEC-08 §7, §14, §15)
# -----------------------------------------------------------------------------


def _validate_top_k(top_k: Optional[int]) -> Optional[int]:
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise RerankerValidationError(
                f"top_k must be a positive integer >= 1 or None, got {top_k!r}"
            )
    return top_k


def validate_rerank_inputs(
    query: str,
    candidates: Sequence[KBArticleResult],
    top_k: Optional[int],
) -> Tuple[str, Tuple[KBArticleResult, ...], Optional[int]]:
    """Validate rerank inputs fail-closed before any transport or scoring call."""
    if not isinstance(query, str) or not query.strip():
        raise RerankerValidationError("query must be a non-empty, non-whitespace string")

    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise RerankerValidationError("candidates must be a sequence of KBArticleResult")

    auth_candidates = tuple(candidates)
    for idx, candidate in enumerate(auth_candidates):
        if not isinstance(candidate, KBArticleResult):
            raise RerankerValidationError(
                f"candidates[{idx}] must be an instance of KBArticleResult, "
                f"got {type(candidate).__name__}"
            )
        if not candidate.content.strip():
            raise RerankerValidationError(
                f"candidates[{idx}].content must be a non-empty, non-whitespace string"
            )

    _validate_top_k(top_k)

    return query.strip(), auth_candidates, top_k


def reconstruct_reranked_results(
    candidates: Sequence[KBArticleResult],
    scored_items: Sequence[RerankItemScore],
    *,
    top_k: Optional[int] = None,
    expected_candidate_count: Optional[int] = None,
    expected_returned_count: Optional[int] = None,
) -> Tuple[RerankedResult, ...]:
    """Verify wire scores fail-closed and reconstruct results from local KBArticleResult objects."""
    auth_candidates = tuple(candidates)
    n = len(auth_candidates)
    expected_count = n if top_k is None else min(top_k, n)

    if expected_candidate_count is not None and expected_candidate_count != n:
        raise RerankerResponseError(
            f"candidate_count mismatch: expected {n}, got {expected_candidate_count}"
        )
    if expected_returned_count is not None and expected_returned_count != expected_count:
        raise RerankerResponseError(
            f"returned_count mismatch: expected {expected_count}, got {expected_returned_count}"
        )
    if len(scored_items) != expected_count:
        raise RerankerResponseError(
            f"Expected {expected_count} reranked item(s), got {len(scored_items)}"
        )

    seen_indices: Set[int] = set()
    reconstructed: List[RerankedResult] = []

    for pos, item in enumerate(scored_items, start=1):
        if not isinstance(item, RerankItemScore):
            raise RerankerResponseError(
                f"scored_items[{pos - 1}] must be RerankItemScore, got {type(item).__name__}"
            )
        idx = item.candidate_index
        if isinstance(idx, bool) or not isinstance(idx, int) or idx < 0 or idx >= n:
            raise RerankerResponseError(
                f"candidate_index {idx!r} at rank {pos} is out of bounds [0, {n - 1}]"
            )
        if idx in seen_indices:
            raise RerankerResponseError(
                f"Duplicate candidate_index {idx} detected in reranker response"
            )
        if item.rerank_rank != pos:
            raise RerankerResponseError(
                f"Expected sequential rerank_rank {pos}, got {item.rerank_rank}"
            )
        if not math.isfinite(item.rerank_score):
            raise RerankerResponseError(
                f"Non-finite rerank_score at rank {pos}: {item.rerank_score!r}"
            )

        seen_indices.add(idx)
        orig = auth_candidates[idx]
        reconstructed.append(
            RerankedResult(
                document_id=orig.document_id,
                chunk_index=orig.chunk_index,
                title=orig.title,
                content=orig.content,
                access_level=orig.access_level,
                retrieval_score=orig.similarity_score,
                rerank_score=float(item.rerank_score),
                original_rank=idx + 1,
                rerank_rank=pos,
                chunk_id=orig.chunk_id,
            )
        )

    return tuple(reconstructed)


def build_unreranked_batch_result(
    candidates: Sequence[KBArticleResult],
    *,
    top_k: Optional[int],
    model_name: Optional[str],
    rerank_ms: float = 0.0,
    request_id: Optional[str] = None,
    fallback_reason: Optional[str] = None,
) -> RerankBatchResult:
    """Wrap Stage-1 candidates in original order without reranking (bypass or fallback)."""
    _validate_top_k(top_k)
    auth_candidates = tuple(candidates)
    sliced = auth_candidates if top_k is None else auth_candidates[:top_k]
    wrapped = tuple(
        RerankedResult(
            document_id=orig.document_id,
            chunk_index=orig.chunk_index,
            title=orig.title,
            content=orig.content,
            access_level=orig.access_level,
            retrieval_score=orig.similarity_score,
            rerank_score=None,
            original_rank=idx + 1,
            rerank_rank=idx + 1,
            chunk_id=orig.chunk_id,
        )
        for idx, orig in enumerate(sliced)
    )
    return RerankBatchResult(
        results=wrapped,
        reranked=False,
        model_name=model_name,
        rerank_ms=rerank_ms,
        request_id=request_id,
        fallback_reason=fallback_reason,
    )


def _handle_rerank_exception(
    exc: RerankerError,
    *,
    config: RerankerConfig,
    candidates: Sequence[KBArticleResult],
    top_k: Optional[int],
    model_name: Optional[str],
    elapsed_ms: float,
    request_id: Optional[str],
) -> RerankBatchResult:
    """Apply Decision A: only transient timeout/connection errors may fall back when opted in."""
    if config.fallback_on_error and isinstance(
        exc,
        (
            RerankerTimeoutError,
            RerankerUnavailableError,
            RerankerInferenceError,
        ),
    ):
        logger.warning(
            "Reranker fallback activated on transient error.",
            extra={
                "category": "reranker_fallback_activated",
                "error_type": type(exc).__name__,
                "request_id": request_id,
                "candidate_count": len(candidates),
            },
        )
        return build_unreranked_batch_result(
            candidates,
            top_k=top_k,
            model_name=model_name,
            rerank_ms=elapsed_ms,
            request_id=request_id,
            fallback_reason=type(exc).__name__,
        )
    raise exc


# -----------------------------------------------------------------------------
# Abstract Client Protocol (SPEC-08 §4.3)
# -----------------------------------------------------------------------------


class BaseRerankerClient(ABC):
    """Abstract base class defining the transport-independent reranker client interface."""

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


# -----------------------------------------------------------------------------
# Deterministic Offline Mock Client (SPEC-08 §4.3, Stage 1)
# -----------------------------------------------------------------------------


class MockRerankerClient(BaseRerankerClient):
    """Offline, deterministic mock reranker client for Tier 1 testing.

    Executes the exact input validation, Decision A/B handling, and authoritative
    local reconstruction path without network calls or model weights.
    """

    def __init__(
        self,
        *,
        mode: str = "token_overlap",
        model_name: str = "mock-cross-encoder",
        config: Optional[RerankerConfig] = None,
        healthy: bool = True,
        score_fn: Optional[Callable[[str, KBArticleResult, int], float]] = None,
        simulate_error: Optional[RerankerError] = None,
    ) -> None:
        if mode not in _VALID_MOCK_MODES and score_fn is None:
            raise RerankerConfigError(
                f"mode must be one of {sorted(_VALID_MOCK_MODES)}, got {mode!r}"
            )
        if not isinstance(model_name, str) or not model_name.strip():
            raise RerankerConfigError("model_name must be a non-empty string")
        if config is None:
            config = RerankerConfig()
        elif not isinstance(config, RerankerConfig):
            raise RerankerConfigError(
                f"config must be RerankerConfig, got {type(config).__name__}"
            )
        if not isinstance(healthy, bool):
            raise RerankerConfigError("healthy must be a boolean")
        if simulate_error is not None and not isinstance(simulate_error, RerankerError):
            raise RerankerConfigError("simulate_error must be a RerankerError instance")

        self._mode = mode
        self._model_name = model_name.strip()
        self._config = config
        self._healthy = healthy
        self._score_fn = score_fn
        self._simulate_error = simulate_error

    @property
    def model_name(self) -> str:
        """Configured mock model identifier."""
        return self._model_name

    @property
    def config(self) -> RerankerConfig:
        """Client configuration governing Decision A/B behavior."""
        return self._config

    def health_check(self) -> bool:
        """Return configured readiness state without network calls."""
        return self._healthy

    def _score_candidate(
        self,
        query: str,
        candidate: KBArticleResult,
        idx: int,
        total: int,
    ) -> float:
        if self._score_fn is not None:
            return float(self._score_fn(query, candidate, idx))
        if self._mode == "reverse":
            return float(idx)
        if self._mode == "identity":
            return float(total - idx)
        query_tokens = set(_TOKEN_PATTERN.findall(query.lower()))
        if not query_tokens:
            return 0.0
        doc_tokens = set(_TOKEN_PATTERN.findall(candidate.content.lower()))
        overlap = len(query_tokens & doc_tokens)
        return (overlap / len(query_tokens)) * 10.0 - 5.0

    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Deterministically score, sort, and reconstruct reranked results offline."""
        t0 = time.perf_counter()
        cleaned_query, auth_candidates, resolved_top_k = validate_rerank_inputs(
            query, candidates, top_k
        )
        n = len(auth_candidates)

        if n == 0:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        if n == 1 and self._config.skip_single_candidate:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                rerank_ms=0.0,
            )

        if self._simulate_error is not None:
            return _handle_rerank_exception(
                self._simulate_error,
                config=self._config,
                candidates=auth_candidates,
                top_k=resolved_top_k,
                model_name=self._model_name,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                request_id="mock-request",
            )

        raw_pairs = [
            (idx, self._score_candidate(cleaned_query, cand, idx, n))
            for idx, cand in enumerate(auth_candidates)
        ]
        raw_pairs.sort(key=lambda pair: (-pair[1], pair[0]))

        sliced = raw_pairs if resolved_top_k is None else raw_pairs[:resolved_top_k]
        scored_items = tuple(
            RerankItemScore(
                candidate_index=orig_idx,
                rerank_score=score,
                rerank_rank=pos,
            )
            for pos, (orig_idx, score) in enumerate(sliced, start=1)
        )

        reconstructed = reconstruct_reranked_results(
            auth_candidates,
            scored_items,
            top_k=resolved_top_k,
            expected_candidate_count=n,
            expected_returned_count=len(sliced),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RerankBatchResult(
            results=reconstructed,
            reranked=True,
            model_name=self._model_name,
            rerank_ms=elapsed_ms,
            request_id="mock-request",
        )


# -----------------------------------------------------------------------------
# In-Process Cross-Encoder Client (M10 Stage 6 Consolidation)
# -----------------------------------------------------------------------------


class CrossEncoderRerankerClient(BaseRerankerClient):
    """Direct in-process CrossEncoder reranking client reusing M8 inference logic.

    Mirrors SentenceTransformerEmbeddingClient lifecycle (`load_model()`, `unload_model()`,
    `is_loaded`) while preserving M8's Identity raw-logit scoring, `only_second` truncation,
    bounded concurrency, deterministic tie-breaking, Decision A fallback, and authoritative
    KBArticleResult reconstruction.
    """

    def __init__(
        self,
        config: Optional[RerankerConfig] = None,
        *,
        local_files_only: Optional[bool] = None,
        cross_encoder: Optional[Any] = None,
    ) -> None:
        if config is None:
            config = RerankerConfig()
        elif not isinstance(config, RerankerConfig):
            raise RerankerConfigError(
                f"config must be RerankerConfig, got {type(config).__name__}"
            )
        if local_files_only is not None and not isinstance(local_files_only, bool):
            raise RerankerConfigError("local_files_only must be a boolean")

        self._config = config
        self._local_files_only = (
            local_files_only
            if local_files_only is not None
            else config.local_files_only
        )
        self._cross_encoder: Optional[Any] = cross_encoder
        self._ready: bool = cross_encoder is not None
        self._quantized: bool = False
        self._load_lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(config.max_concurrent_requests)

    @property
    def config(self) -> RerankerConfig:
        """Client configuration."""
        return self._config

    @property
    def is_loaded(self) -> bool:
        """Return True when CrossEncoder weights are resident and ready."""
        return self._ready and self._cross_encoder is not None

    @property
    def is_quantized(self) -> bool:
        """Return True when loaded CrossEncoder linear weights use dynamic INT8."""
        return self.is_loaded and self._quantized

    @property
    def model_name(self) -> str:
        """Configured cross-encoder model identifier."""
        return self._config.model_name

    @property
    def device(self) -> str:
        """Target inference device."""
        return self._config.device

    @property
    def max_length(self) -> int:
        """Configured maximum sequence token length."""
        return self._config.max_length

    def health_check(self) -> bool:
        """Return True when the in-process model is loaded and ready."""
        return self.is_loaded

    def load_model(self) -> None:
        """Idempotently load CrossEncoder weights with Identity activation and run warmup."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            if self._cross_encoder is not None:
                self._ready = True
                return

            if not HAS_CROSS_ENCODER or CrossEncoder is None or torch is None:
                raise RerankerUnavailableError(
                    "CrossEncoder dependencies (sentence-transformers / torch) are not installed."
                )

            try:
                ce = CrossEncoder(
                    self._config.model_name,
                    max_length=self._config.max_length,
                    device=self._config.device,
                    local_files_only=self._local_files_only,
                    default_activation_function=torch.nn.Identity(),
                )
                ce.model.eval()
                quantized = False
                if self._config.dynamic_quantization:
                    target_dev = str(
                        getattr(ce, "_target_device", self._config.device)
                    ).lower()
                    if "cuda" in target_dev:
                        raise RerankerConfigError(
                            "dynamic_quantization is only supported on CPU, not CUDA"
                        )
                    quant_mod = getattr(
                        getattr(torch, "ao", None), "quantization", None
                    ) or getattr(torch, "quantization", None)
                    if quant_mod is None or not hasattr(quant_mod, "quantize_dynamic"):
                        raise RerankerUnavailableError(
                            "PyTorch dynamic quantization API is unavailable."
                        )
                    ce.model = quant_mod.quantize_dynamic(
                        ce.model,
                        {torch.nn.Linear},
                        dtype=torch.qint8,
                    )
                    ce.model.eval()
                    quantized = True
                    gc.collect()
                self._cross_encoder = ce
                self._ready = True
                self._quantized = quantized
                self._score_pairs(
                    "warmup query",
                    ["warmup passage"],
                    request_id="startup-warmup",
                )
            except (RerankerConfigError, RerankerValidationError):
                self._clear_model_unlocked()
                raise
            except (RerankerUnavailableError, RerankerInferenceError):
                self._clear_model_unlocked()
                raise
            except Exception as exc:
                self._clear_model_unlocked()
                raise RerankerUnavailableError(
                    f"Failed to load reranking model '{self._config.model_name}' "
                    f"(local_files_only={self._local_files_only}): {type(exc).__name__}"
                ) from exc

    def _clear_model_unlocked(self) -> None:
        self._ready = False
        self._quantized = False
        self._cross_encoder = None
        gc.collect()

    def unload_model(self) -> None:
        """Release model weights from memory and mark client unready."""
        with self._load_lock:
            self._clear_model_unlocked()

    def _validate_bounds(
        self,
        cleaned_query: str,
        auth_candidates: Tuple[KBArticleResult, ...],
        top_k: Optional[int],
    ) -> None:
        if len(cleaned_query) > self._config.max_query_chars:
            raise RerankerValidationError(
                f"query exceeds maximum length of {self._config.max_query_chars} characters."
            )
        if len(auth_candidates) > self._config.max_candidates:
            raise RerankerValidationError(
                f"candidates count exceeds maximum of {self._config.max_candidates}."
            )
        if top_k is not None and top_k > self._config.max_candidates:
            raise RerankerValidationError(
                f"top_k exceeds maximum of {self._config.max_candidates}."
            )
        for idx, cand in enumerate(auth_candidates):
            if len(cand.content) > self._config.max_content_chars:
                raise RerankerValidationError(
                    f"candidates[{idx}].content exceeds maximum length of "
                    f"{self._config.max_content_chars} characters."
                )

    @staticmethod
    def _extract_raw_logits(logits_tensor: Any) -> List[float]:
        """Extract scalar raw logits regardless of (B,) or (B, 1) tensor shape."""
        if hasattr(logits_tensor, "detach"):
            logits_tensor = logits_tensor.detach()
        if hasattr(logits_tensor, "cpu"):
            logits_tensor = logits_tensor.cpu()
        if hasattr(logits_tensor, "tolist"):
            raw = logits_tensor.tolist()
        else:
            raw = list(logits_tensor)

        scores: List[float] = []
        for item in raw:
            val = item[0] if isinstance(item, (list, tuple)) else item
            fval = float(val)
            if not math.isfinite(fval):
                raise RerankerInferenceError("Model produced non-finite rerank score.")
            scores.append(fval)
        return scores

    @staticmethod
    def _can_build_pretokenized_batch(tokenizer: Any) -> bool:
        """Return True when tokenizer matches [CLS] q [SEP] c [SEP] right-padded layout."""
        if torch is None:
            return False
        if not callable(getattr(tokenizer, "num_special_tokens_to_add", None)) or not callable(
            getattr(tokenizer, "build_inputs_with_special_tokens", None)
        ):
            return False
        cls_id = getattr(tokenizer, "cls_token_id", None)
        sep_id = getattr(tokenizer, "sep_token_id", None)
        pad_id = getattr(tokenizer, "pad_token_id", None)
        padding_side = getattr(tokenizer, "padding_side", None)
        if any(
            isinstance(tid, bool) or not isinstance(tid, int)
            for tid in (cls_id, sep_id, pad_id)
        ) or padding_side != "right":
            return False
        try:
            if tokenizer.num_special_tokens_to_add(pair=True) != 3:
                return False
            return tokenizer.build_inputs_with_special_tokens([11], [22]) == [
                cls_id,
                11,
                sep_id,
                22,
                sep_id,
            ]
        except Exception:
            return False

    @staticmethod
    def _build_pretokenized_pair_batch(
        *,
        query_ids: Sequence[int],
        cand_ids_batch: Sequence[Sequence[int]],
        cls_id: int,
        sep_id: int,
        pad_id: int,
        max_cand_tokens: int,
        include_token_type_ids: bool,
    ) -> Dict[str, Any]:
        """Assemble right-padded pair tensors directly without re-tokenizing text."""
        q_prefix = [cls_id, *query_ids, sep_id]
        q_prefix_len = len(q_prefix)

        seqs: List[Tuple[List[int], int]] = []
        max_seq_len = 0
        for cand_ids in cand_ids_batch:
            c_slice = (
                cand_ids[:max_cand_tokens]
                if len(cand_ids) > max_cand_tokens
                else cand_ids
            )
            seq = [*q_prefix, *c_slice, sep_id]
            seq_len = len(seq)
            if seq_len > max_seq_len:
                max_seq_len = seq_len
            seqs.append((seq, len(c_slice) + 1))

        batch_len = len(seqs)
        input_ids = torch.full((batch_len, max_seq_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_len, max_seq_len), dtype=torch.long)
        encoded: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if include_token_type_ids:
            token_type_ids = torch.zeros((batch_len, max_seq_len), dtype=torch.long)
            encoded["token_type_ids"] = token_type_ids

        for row_idx, (seq, second_seg_len) in enumerate(seqs):
            seq_len = len(seq)
            input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_idx, :seq_len] = 1
            if include_token_type_ids:
                token_type_ids[row_idx, q_prefix_len : q_prefix_len + second_seg_len] = 1

        return encoded

    def _score_pairs(
        self,
        query: str,
        contents: Sequence[str],
        *,
        request_id: str,
    ) -> List[float]:
        """Compute raw logits preserving 100% of query tokens via truncation='only_second'."""
        ce = self._cross_encoder
        if not self._ready or ce is None:
            raise RerankerUnavailableError("Reranking model is not loaded.")

        content_list = list(contents)
        n_items = len(content_list)
        if n_items == 0:
            return []

        acquired = self._semaphore.acquire(timeout=self._config.queue_timeout_seconds)
        if not acquired:
            raise RerankerTimeoutError(
                "Cross-encoder inference busy; concurrency limit reached."
            )

        try:
            tokenizer = ce.tokenizer
            query_encoded = tokenizer(
                query,
                add_special_tokens=False,
                truncation=False,
            )
            query_ids = list(query_encoded["input_ids"])
            query_len = len(query_ids)
            max_query_tokens = self._config.max_length - 3
            if query_len > max_query_tokens:
                raise RerankerValidationError(
                    f"Query exceeds maximum token budget ({max_query_tokens} tokens) "
                    f"for sequence length {self._config.max_length}."
                )

            cand_encoded = tokenizer(
                content_list,
                add_special_tokens=False,
                truncation=False,
            )
            cand_ids_list = cand_encoded["input_ids"]
            for idx, cand_ids in enumerate(cand_ids_list):
                if query_len + len(cand_ids) + 3 > self._config.max_length:
                    logger.warning(
                        "Candidate content exceeded cross-encoder token budget and was truncated.",
                        extra={
                            "category": "reranker_input_truncated",
                            "request_id": request_id,
                            "candidate_index": idx,
                            "max_length": self._config.max_length,
                        },
                    )

            if hasattr(ce, "model") and hasattr(ce.model, "eval"):
                ce.model.eval()

            inference_ctx = (
                torch.inference_mode() if torch is not None else nullcontext()
            )
            batch_size = self._config.batch_size
            target_device = getattr(ce, "_target_device", None)

            # Length-bucketed mini-batch ordering cuts cross-candidate padding overhead
            # while scattering scores back to the exact original candidate indices.
            if self._config.length_bucket_batching and n_items > batch_size and n_items > 1:
                order = sorted(
                    range(n_items),
                    key=lambda idx: (len(cand_ids_list[idx]), idx),
                )
            else:
                order = list(range(n_items))

            use_pretokenized = self._can_build_pretokenized_batch(tokenizer)
            if use_pretokenized:
                cls_id = int(tokenizer.cls_token_id)
                sep_id = int(tokenizer.sep_token_id)
                pad_id = int(tokenizer.pad_token_id)
                max_cand_tokens = max(0, self._config.max_length - 3 - query_len)
                input_names = getattr(
                    tokenizer,
                    "model_input_names",
                    ("input_ids", "token_type_ids", "attention_mask"),
                )
                include_token_type_ids = "token_type_ids" in input_names

            scores: List[float] = [0.0] * n_items
            scored_count = 0

            with inference_ctx:
                for start in range(0, n_items, batch_size):
                    batch_indices = order[start : start + batch_size]
                    if use_pretokenized:
                        encoded = self._build_pretokenized_pair_batch(
                            query_ids=query_ids,
                            cand_ids_batch=[cand_ids_list[i] for i in batch_indices],
                            cls_id=cls_id,
                            sep_id=sep_id,
                            pad_id=pad_id,
                            max_cand_tokens=max_cand_tokens,
                            include_token_type_ids=include_token_type_ids,
                        )
                    else:
                        batch_contents = [content_list[i] for i in batch_indices]
                        batch_queries = [query] * len(batch_contents)
                        encoded = tokenizer(
                            batch_queries,
                            batch_contents,
                            padding=True,
                            truncation="only_second",
                            max_length=self._config.max_length,
                            return_tensors="pt",
                        )
                    if target_device is not None and hasattr(encoded, "items"):
                        encoded = {
                            k: (v.to(target_device) if hasattr(v, "to") else v)
                            for k, v in encoded.items()
                        }
                    output = ce.model(**encoded, return_dict=True)
                    logits = output.logits if hasattr(output, "logits") else output
                    batch_scores = self._extract_raw_logits(logits)
                    if len(batch_scores) != len(batch_indices):
                        raise RerankerInferenceError(
                            f"Score count mismatch: expected {len(batch_indices)}, "
                            f"got {len(batch_scores)}."
                        )
                    for orig_idx, score in zip(batch_indices, batch_scores):
                        scores[orig_idx] = score
                    scored_count += len(batch_scores)

            if scored_count != n_items:
                raise RerankerInferenceError(
                    f"Score count mismatch: expected {n_items}, got {scored_count}."
                )
            return scores
        except (RerankerValidationError, RerankerUnavailableError, RerankerTimeoutError, RerankerInferenceError):
            raise
        except Exception as exc:
            logger.error(
                "Cross-encoder inference failed.",
                extra={
                    "category": "reranker_inference_error",
                    "request_id": request_id,
                    "error_type": type(exc).__name__,
                },
            )
            raise RerankerInferenceError("Cross-encoder inference failed.") from exc
        finally:
            self._semaphore.release()

    def rerank(
        self,
        query: str,
        candidates: Sequence[KBArticleResult],
        *,
        top_k: Optional[int] = None,
    ) -> RerankBatchResult:
        """Score candidates in-process and reconstruct authoritative RerankedResult items."""
        t0 = time.perf_counter()
        cleaned_query, auth_candidates, resolved_top_k = validate_rerank_inputs(
            query, candidates, top_k
        )
        self._validate_bounds(cleaned_query, auth_candidates, resolved_top_k)
        n = len(auth_candidates)

        if n == 0:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._config.model_name,
                rerank_ms=0.0,
            )

        if n == 1 and self._config.skip_single_candidate:
            return build_unreranked_batch_result(
                auth_candidates,
                top_k=resolved_top_k,
                model_name=self._config.model_name,
                rerank_ms=0.0,
            )

        request_id = str(uuid.uuid4())
        try:
            if not self.is_loaded:
                self.load_model()

            contents = [cand.content for cand in auth_candidates]
            scores = self._score_pairs(cleaned_query, contents, request_id=request_id)

            scored_pairs = [
                (idx, float(score))
                for idx, score in enumerate(scores)
            ]
            # Deterministic sort: descending score, tie-break ascending candidate index
            scored_pairs.sort(key=lambda pair: (-pair[1], pair[0]))

            sliced = (
                scored_pairs if resolved_top_k is None else scored_pairs[:resolved_top_k]
            )
            scored_items = tuple(
                RerankItemScore(
                    candidate_index=orig_idx,
                    rerank_score=score,
                    rerank_rank=pos,
                )
                for pos, (orig_idx, score) in enumerate(sliced, start=1)
            )
            reconstructed = reconstruct_reranked_results(
                auth_candidates,
                scored_items,
                top_k=resolved_top_k,
                expected_candidate_count=n,
                expected_returned_count=len(sliced),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.debug(
                "Completed internal cross-encoder rerank.",
                extra={
                    "category": "internal_rerank_completed",
                    "request_id": request_id,
                    "candidate_count": n,
                    "returned_count": len(reconstructed),
                    "rerank_ms": round(elapsed_ms, 3),
                },
            )
            return RerankBatchResult(
                results=reconstructed,
                reranked=True,
                model_name=self._config.model_name,
                rerank_ms=elapsed_ms,
                request_id=request_id,
            )
        except (
            RerankerConfigError,
            RerankerValidationError,
            RerankerResponseError,
        ):
            raise
        except RerankerError as exc:
            return _handle_rerank_exception(
                exc,
                config=self._config,
                candidates=auth_candidates,
                top_k=resolved_top_k,
                model_name=self._config.model_name,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                request_id=request_id,
            )
