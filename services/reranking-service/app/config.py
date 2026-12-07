"""Environment-driven settings and fail-closed startup validation for reranking service.

Milestone M8 Stage 2 deliverable grounded in:
- docs/specs/SPEC-08-reranking-service.md (§5, §10.1, §11.2, §18)
- docs/plans/08-reranking-service-plan.md
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any, Dict, Optional

# -----------------------------------------------------------------------------
# Defaults (SPEC-08 §11.2)
# -----------------------------------------------------------------------------

DEFAULT_ENV = "production"
DEFAULT_AUTH_REQUIRED = True
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001
DEFAULT_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_DEVICE = "cpu"
DEFAULT_MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 32
DEFAULT_LOCAL_FILES_ONLY = False
DEFAULT_MAX_CANDIDATES = 50
DEFAULT_MAX_QUERY_CHARS = 4096
DEFAULT_MAX_CONTENT_CHARS = 16384
DEFAULT_MAX_CONCURRENT_REQUESTS = 2
DEFAULT_QUEUE_TIMEOUT_SECONDS = 5.0
DEFAULT_LOG_LEVEL = "INFO"

VALID_ENVS = frozenset({"production", "development"})
VALID_DEVICES = frozenset({"cpu", "cuda", "auto"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ServiceConfigError(Exception):
    """Raised when service configuration violates security or validation invariants."""


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ServiceConfigError(f"{field_name} must be a boolean, got {type(value).__name__}")
    return value


def _require_int(value: Any, field_name: str, *, minimum: int, maximum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ServiceConfigError(f"{field_name} must be an integer >= {minimum}, got {value!r}")
    if maximum is not None and value > maximum:
        raise ServiceConfigError(
            f"{field_name} must be <= {maximum}, got {value!r}"
        )
    return value


def _require_positive_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceConfigError(f"{field_name} must be a finite float, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ServiceConfigError(f"{field_name} must be a positive finite float, got {value!r}")
    return fval


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in {"1", "true", "yes", "on"}:
        return True
    if norm in {"0", "false", "no", "off"}:
        return False
    raise ServiceConfigError(f"Invalid {name} value {raw!r}: expected boolean ('true'/'false')")


def _parse_env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ServiceConfigError(f"Invalid {name} value {raw!r}: must be integer") from exc


def _parse_env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ServiceConfigError(f"Invalid {name} value {raw!r}: must be float") from exc


@dataclass(frozen=True)
class ServiceSettings:
    """Immutable configuration for the independent FastAPI reranking service.

    Enforces fail-closed startup authentication rules (SPEC-08 §10.1) and
    omits `api_key` from `repr()`, `str()`, and safe metadata dictionaries.
    """

    env: str = DEFAULT_ENV
    auth_required: bool = DEFAULT_AUTH_REQUIRED
    api_key: Optional[str] = field(default=None, repr=False)
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    model_name: str = DEFAULT_MODEL_NAME
    device: str = DEFAULT_DEVICE
    max_length: int = DEFAULT_MAX_LENGTH
    batch_size: int = DEFAULT_BATCH_SIZE
    local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    max_query_chars: int = DEFAULT_MAX_QUERY_CHARS
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS
    max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS
    queue_timeout_seconds: float = DEFAULT_QUEUE_TIMEOUT_SECONDS
    log_level: str = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        if not isinstance(self.env, str) or self.env.strip().lower() not in VALID_ENVS:
            raise ServiceConfigError(
                f"env must be one of {sorted(VALID_ENVS)}, got {self.env!r}"
            )
        normalized_env = self.env.strip().lower()
        object.__setattr__(self, "env", normalized_env)

        _require_bool(self.auth_required, "auth_required")

        if normalized_env == "production" and not self.auth_required:
            raise ServiceConfigError(
                "Unauthenticated mode (RERANKER_AUTH_REQUIRED=false) is forbidden when "
                "RERANKER_ENV='production'"
            )

        cleaned_key: Optional[str]
        if self.api_key is None:
            cleaned_key = None
        else:
            if not isinstance(self.api_key, str):
                raise ServiceConfigError("api_key must be a string when provided")
            stripped_key = self.api_key.strip()
            cleaned_key = stripped_key if stripped_key else None
        object.__setattr__(self, "api_key", cleaned_key)

        if self.auth_required and cleaned_key is None:
            raise ServiceConfigError(
                "RERANKER_API_KEY must be configured when authentication is required "
                "(no silent fallback to unauthenticated mode)"
            )

        if not isinstance(self.host, str) or not self.host.strip():
            raise ServiceConfigError("host must be a non-empty string")
        object.__setattr__(self, "host", self.host.strip())

        _require_int(self.port, "port", minimum=1, maximum=65535)

        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ServiceConfigError("model_name must be a non-empty string")
        object.__setattr__(self, "model_name", self.model_name.strip())

        if not isinstance(self.device, str) or self.device.strip().lower() not in VALID_DEVICES:
            raise ServiceConfigError(
                f"device must be one of {sorted(VALID_DEVICES)}, got {self.device!r}"
            )
        object.__setattr__(self, "device", self.device.strip().lower())

        _require_int(self.max_length, "max_length", minimum=8)
        _require_int(self.batch_size, "batch_size", minimum=1)
        _require_bool(self.local_files_only, "local_files_only")
        _require_int(self.max_candidates, "max_candidates", minimum=1)
        _require_int(self.max_query_chars, "max_query_chars", minimum=1)
        _require_int(self.max_content_chars, "max_content_chars", minimum=1)
        _require_int(self.max_concurrent_requests, "max_concurrent_requests", minimum=1)

        q_timeout = _require_positive_float(
            self.queue_timeout_seconds, "queue_timeout_seconds"
        )
        object.__setattr__(self, "queue_timeout_seconds", q_timeout)

        if (
            not isinstance(self.log_level, str)
            or self.log_level.strip().upper() not in VALID_LOG_LEVELS
        ):
            raise ServiceConfigError(
                f"log_level must be one of {sorted(VALID_LOG_LEVELS)}, got {self.log_level!r}"
            )
        object.__setattr__(self, "log_level", self.log_level.strip().upper())

    def __str__(self) -> str:
        """Return safe string representation omitting secrets."""
        return self.__repr__()

    def to_safe_dict(self) -> Dict[str, Any]:
        """Return non-sensitive configuration metadata (excludes api_key)."""
        return {
            "env": self.env,
            "auth_required": self.auth_required,
            "host": self.host,
            "port": self.port,
            "model_name": self.model_name,
            "device": self.device,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "local_files_only": self.local_files_only,
            "max_candidates": self.max_candidates,
            "max_query_chars": self.max_query_chars,
            "max_content_chars": self.max_content_chars,
            "max_concurrent_requests": self.max_concurrent_requests,
            "queue_timeout_seconds": self.queue_timeout_seconds,
            "log_level": self.log_level,
        }

    @classmethod
    def from_env(cls) -> ServiceSettings:
        """Construct ServiceSettings from RERANKER_* environment variables."""
        raw_api_key = os.environ.get("RERANKER_API_KEY")
        return cls(
            env=os.environ.get("RERANKER_ENV", DEFAULT_ENV),
            auth_required=_parse_env_bool("RERANKER_AUTH_REQUIRED", DEFAULT_AUTH_REQUIRED),
            api_key=raw_api_key,
            host=os.environ.get("RERANKER_HOST", DEFAULT_HOST),
            port=_parse_env_int("RERANKER_PORT", DEFAULT_PORT),
            model_name=os.environ.get("RERANKER_MODEL_NAME", DEFAULT_MODEL_NAME),
            device=os.environ.get("RERANKER_DEVICE", DEFAULT_DEVICE),
            max_length=_parse_env_int("RERANKER_MAX_LENGTH", DEFAULT_MAX_LENGTH),
            batch_size=_parse_env_int("RERANKER_BATCH_SIZE", DEFAULT_BATCH_SIZE),
            local_files_only=_parse_env_bool(
                "RERANKER_LOCAL_FILES_ONLY", DEFAULT_LOCAL_FILES_ONLY
            ),
            max_candidates=_parse_env_int("RERANKER_MAX_CANDIDATES", DEFAULT_MAX_CANDIDATES),
            max_query_chars=_parse_env_int("RERANKER_MAX_QUERY_CHARS", DEFAULT_MAX_QUERY_CHARS),
            max_content_chars=_parse_env_int(
                "RERANKER_MAX_CONTENT_CHARS", DEFAULT_MAX_CONTENT_CHARS
            ),
            max_concurrent_requests=_parse_env_int(
                "RERANKER_MAX_CONCURRENT_REQUESTS", DEFAULT_MAX_CONCURRENT_REQUESTS
            ),
            queue_timeout_seconds=_parse_env_float(
                "RERANKER_QUEUE_TIMEOUT_SECONDS", DEFAULT_QUEUE_TIMEOUT_SECONDS
            ),
            log_level=os.environ.get("RERANKER_LOG_LEVEL", DEFAULT_LOG_LEVEL),
        )
