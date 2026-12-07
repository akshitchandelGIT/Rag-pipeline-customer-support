"""Cross-encoder model manager with query preservation and only_second truncation.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§8, §9)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
import gc
import logging
import math
import threading
from typing import Any, List, Optional, Sequence

try:
    import torch
    from sentence_transformers import CrossEncoder

    HAS_CROSS_ENCODER = True
except ImportError:
    torch = None
    CrossEncoder = None
    HAS_CROSS_ENCODER = False

from app.config import ServiceSettings
from app.errors import (
    ServiceInferenceError,
    ServiceUnavailableError,
    ServiceValidationError,
)

logger = logging.getLogger(__name__)


class BaseRerankerModelManager(ABC):
    """Abstract model manager interface enabling offline test stubbing."""

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """Return True when the model is loaded and ready for inference."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Configured model identifier."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Target inference device."""

    @property
    @abstractmethod
    def max_length(self) -> int:
        """Configured maximum sequence token length."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory and mark manager ready."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights and mark manager unready."""

    @abstractmethod
    def score(
        self,
        query: str,
        contents: Sequence[str],
        *,
        request_id: str = "",
    ) -> List[float]:
        """Compute raw relevance logits for (query, content) pairs."""


class CrossEncoderManager(BaseRerankerModelManager):
    """Manages CrossEncoder lifecycle and raw-logit scoring with truncation='only_second'."""

    def __init__(
        self,
        settings: ServiceSettings,
        *,
        cross_encoder: Optional[Any] = None,
    ) -> None:
        self._settings = settings
        self._cross_encoder: Optional[Any] = cross_encoder
        self._ready: bool = cross_encoder is not None
        self._semaphore = threading.BoundedSemaphore(settings.max_concurrent_requests)

    @property
    def is_ready(self) -> bool:
        return self._ready and self._cross_encoder is not None

    @property
    def model_name(self) -> str:
        return self._settings.model_name

    @property
    def device(self) -> str:
        return self._settings.device

    @property
    def max_length(self) -> int:
        return self._settings.max_length

    def load(self) -> None:
        """Load CrossEncoder with Identity activation for raw logits and run warm-up."""
        if self._cross_encoder is not None:
            self._ready = True
            return

        if not HAS_CROSS_ENCODER or CrossEncoder is None or torch is None:
            raise ServiceUnavailableError(
                "CrossEncoder dependencies (sentence-transformers / torch) are not installed."
            )

        try:
            ce = CrossEncoder(
                self._settings.model_name,
                max_length=self._settings.max_length,
                device=self._settings.device,
                local_files_only=self._settings.local_files_only,
                default_activation_function=torch.nn.Identity(),
            )
            ce.model.eval()
            self._cross_encoder = ce
            self._ready = True
            self.score("warmup query", ["warmup passage"], request_id="startup-warmup")
        except ServiceValidationError:
            self.unload()
            raise
        except Exception as exc:
            self.unload()
            raise ServiceUnavailableError(
                f"Failed to load reranking model: {type(exc).__name__}"
            ) from exc

    def unload(self) -> None:
        """Release model weights from memory."""
        self._ready = False
        self._cross_encoder = None
        gc.collect()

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
                raise ServiceInferenceError("Model produced non-finite rerank score.")
            scores.append(fval)
        return scores

    def score(
        self,
        query: str,
        contents: Sequence[str],
        *,
        request_id: str = "",
    ) -> List[float]:
        """Score pairs preserving 100% of query tokens via truncation='only_second'."""
        if not self.is_ready or self._cross_encoder is None:
            raise ServiceUnavailableError("Reranking model is not loaded.")

        content_list = list(contents)
        if not content_list:
            return []

        acquired = self._semaphore.acquire(timeout=self._settings.queue_timeout_seconds)
        if not acquired:
            raise ServiceUnavailableError(
                "Reranking service is busy; concurrency limit reached."
            )

        try:
            ce = self._cross_encoder
            tokenizer = ce.tokenizer

            query_encoded = tokenizer(
                query,
                add_special_tokens=False,
                truncation=False,
            )
            query_len = len(query_encoded["input_ids"])
            max_query_tokens = self._settings.max_length - 3
            if query_len > max_query_tokens:
                raise ServiceValidationError(
                    f"Query exceeds maximum token budget ({max_query_tokens} tokens) "
                    f"for sequence length {self._settings.max_length}."
                )

            # Inspect candidate token counts to emit content-free truncation warnings
            cand_encoded = tokenizer(
                content_list,
                add_special_tokens=False,
                truncation=False,
            )
            for idx, cand_ids in enumerate(cand_encoded["input_ids"]):
                if query_len + len(cand_ids) + 3 > self._settings.max_length:
                    logger.warning(
                        "Candidate content exceeded cross-encoder token budget and was truncated.",
                        extra={
                            "category": "reranker_input_truncated",
                            "request_id": request_id,
                            "candidate_index": idx,
                            "max_length": self._settings.max_length,
                        },
                    )

            if hasattr(ce, "model") and hasattr(ce.model, "eval"):
                ce.model.eval()

            inference_ctx = (
                torch.inference_mode() if torch is not None else nullcontext()
            )
            scores: List[float] = []
            batch_size = self._settings.batch_size
            target_device = getattr(ce, "_target_device", None)

            with inference_ctx:
                for start in range(0, len(content_list), batch_size):
                    batch_contents = content_list[start : start + batch_size]
                    batch_queries = [query] * len(batch_contents)
                    encoded = tokenizer(
                        batch_queries,
                        batch_contents,
                        padding=True,
                        truncation="only_second",
                        max_length=self._settings.max_length,
                        return_tensors="pt",
                    )
                    if target_device is not None and hasattr(encoded, "items"):
                        encoded = {
                            k: (v.to(target_device) if hasattr(v, "to") else v)
                            for k, v in encoded.items()
                        }
                    output = ce.model(**encoded, return_dict=True)
                    logits = output.logits if hasattr(output, "logits") else output
                    scores.extend(self._extract_raw_logits(logits))

            if len(scores) != len(content_list):
                raise ServiceInferenceError(
                    f"Score count mismatch: expected {len(content_list)}, got {len(scores)}."
                )
            return scores
        except (ServiceValidationError, ServiceUnavailableError, ServiceInferenceError):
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
            raise ServiceInferenceError("Cross-encoder inference failed.") from exc
        finally:
            self._semaphore.release()
