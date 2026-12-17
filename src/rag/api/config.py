"""Configuration for the M9 HTTP document ingestion API (`RAG_API_*`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

from src.rag.ingestion.exceptions import IngestionConfigError
from src.rag.ingestion.models import _parse_env_bool, _parse_env_int

DEFAULT_API_ENV = "production"
DEFAULT_API_AUTH_REQUIRED = True
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8004
DEFAULT_API_LOG_LEVEL = "INFO"
DEFAULT_ALLOWED_INTERNAL_SERVICES: Tuple[str, ...] = ("agentic-backend",)
DEFAULT_HMAC_MAX_SKEW_SECONDS = 60
DEFAULT_HMAC_REPLAY_TTL_SECONDS = 120
DEFAULT_MAX_MULTIPART_OVERHEAD_BYTES = 1 * 1024 * 1024  # 1 MiB slack above PDF ceiling

VALID_API_ENVS = frozenset({"production", "development"})
VALID_API_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _parse_allowed_services(raw: Optional[str]) -> Tuple[str, ...]:
    if raw is None:
        return DEFAULT_ALLOWED_INTERNAL_SERVICES
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    deduped = tuple(dict.fromkeys(parts))
    if not deduped:
        raise IngestionConfigError(
            "RAG_API_ALLOWED_INTERNAL_SERVICES must contain at least one service ID"
        )
    return deduped


@dataclass(frozen=True)
class ApiSettings:
    """Validated HTTP ingestion API settings with production fail-closed checks."""

    env: str = DEFAULT_API_ENV
    auth_required: bool = DEFAULT_API_AUTH_REQUIRED
    service_token: Optional[str] = field(default=None, repr=False)
    internal_service_key: Optional[str] = field(default=None, repr=False)
    allowed_internal_services: Tuple[str, ...] = DEFAULT_ALLOWED_INTERNAL_SERVICES
    hmac_max_skew_seconds: int = DEFAULT_HMAC_MAX_SKEW_SECONDS
    hmac_replay_ttl_seconds: int = DEFAULT_HMAC_REPLAY_TTL_SECONDS
    max_multipart_overhead_bytes: int = DEFAULT_MAX_MULTIPART_OVERHEAD_BYTES
    host: str = DEFAULT_API_HOST
    port: int = DEFAULT_API_PORT
    log_level: str = DEFAULT_API_LOG_LEVEL

    def __post_init__(self) -> None:
        if not isinstance(self.env, str) or not self.env.strip():
            raise IngestionConfigError("RAG_API_ENV must be a non-empty string")
        normalized_env = self.env.strip().lower()
        if normalized_env not in VALID_API_ENVS:
            raise IngestionConfigError(
                f"RAG_API_ENV must be one of {sorted(VALID_API_ENVS)}, got {self.env!r}"
            )
        object.__setattr__(self, "env", normalized_env)

        if not isinstance(self.auth_required, bool):
            raise IngestionConfigError("RAG_API_AUTH_REQUIRED must be a boolean")

        cleaned_token: Optional[str] = None
        if self.service_token is not None:
            if not isinstance(self.service_token, str):
                raise IngestionConfigError("RAG_API_SERVICE_TOKEN must be a string")
            stripped = self.service_token.strip()
            cleaned_token = stripped if stripped else None
        object.__setattr__(self, "service_token", cleaned_token)

        cleaned_hmac_key: Optional[str] = None
        if self.internal_service_key is not None:
            if not isinstance(self.internal_service_key, str):
                raise IngestionConfigError("RAG_API_INTERNAL_SERVICE_KEY must be a string")
            stripped_key = self.internal_service_key.strip()
            cleaned_hmac_key = stripped_key if stripped_key else None
        object.__setattr__(self, "internal_service_key", cleaned_hmac_key)

        if isinstance(self.allowed_internal_services, str):
            object.__setattr__(
                self,
                "allowed_internal_services",
                _parse_allowed_services(self.allowed_internal_services),
            )
        elif isinstance(self.allowed_internal_services, (list, tuple, set, frozenset)):
            cleaned_services = tuple(
                dict.fromkeys(
                    s.strip()
                    for s in self.allowed_internal_services
                    if isinstance(s, str) and s.strip()
                )
            )
            if not cleaned_services:
                raise IngestionConfigError(
                    "allowed_internal_services must contain at least one service ID"
                )
            object.__setattr__(self, "allowed_internal_services", cleaned_services)
        else:
            raise IngestionConfigError(
                "allowed_internal_services must be a sequence or comma-separated string"
            )

        for field_name, val, minimum in (
            ("hmac_max_skew_seconds", self.hmac_max_skew_seconds, 1),
            ("hmac_replay_ttl_seconds", self.hmac_replay_ttl_seconds, 1),
            ("max_multipart_overhead_bytes", self.max_multipart_overhead_bytes, 1024),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
                raise IngestionConfigError(
                    f"{field_name} must be an integer >= {minimum}, got {val!r}"
                )

        if normalized_env != "development" and not self.auth_required:
            raise IngestionConfigError(
                "RAG_API_AUTH_REQUIRED cannot be false when RAG_API_ENV=production"
            )
        if self.auth_required and cleaned_token is None and cleaned_hmac_key is None:
            raise IngestionConfigError(
                "RAG_API_SERVICE_TOKEN or RAG_API_INTERNAL_SERVICE_KEY must be set when RAG_API_AUTH_REQUIRED=true"
            )

        if not isinstance(self.host, str) or not self.host.strip():
            raise IngestionConfigError("RAG_API_HOST must be a non-empty string")
        object.__setattr__(self, "host", self.host.strip())

        if isinstance(self.port, bool) or not isinstance(self.port, int) or not (
            1 <= self.port <= 65535
        ):
            raise IngestionConfigError(
                f"RAG_API_PORT must be an integer between 1 and 65535, got {self.port!r}"
            )

        if not isinstance(self.log_level, str) or not self.log_level.strip():
            raise IngestionConfigError("RAG_API_LOG_LEVEL must be a non-empty string")
        normalized_level = self.log_level.strip().upper()
        if normalized_level not in VALID_API_LOG_LEVELS:
            raise IngestionConfigError(
                f"RAG_API_LOG_LEVEL must be one of {sorted(VALID_API_LOG_LEVELS)}, got {self.log_level!r}"
            )
        object.__setattr__(self, "log_level", normalized_level)

    def __str__(self) -> str:
        token_mask = "***" if self.service_token is not None else "None"
        hmac_mask = "***" if self.internal_service_key is not None else "None"
        return (
            f"ApiSettings(env={self.env!r}, auth_required={self.auth_required}, "
            f"service_token={token_mask!r}, internal_service_key={hmac_mask!r}, "
            f"allowed_internal_services={self.allowed_internal_services!r}, "
            f"hmac_max_skew_seconds={self.hmac_max_skew_seconds}, "
            f"hmac_replay_ttl_seconds={self.hmac_replay_ttl_seconds}, "
            f"host={self.host!r}, port={self.port}, log_level={self.log_level!r})"
        )

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Load API settings exclusively from `RAG_API_*` environment variables."""
        raw_hmac_key = os.environ.get("RAG_API_INTERNAL_SERVICE_KEY")
        if raw_hmac_key is None:
            raw_hmac_key = os.environ.get("INTERNAL_SERVICE_KEY")
        return cls(
            env=os.environ.get("RAG_API_ENV", DEFAULT_API_ENV),
            auth_required=_parse_env_bool(
                "RAG_API_AUTH_REQUIRED", DEFAULT_API_AUTH_REQUIRED
            ),
            service_token=os.environ.get("RAG_API_SERVICE_TOKEN"),
            internal_service_key=raw_hmac_key,
            allowed_internal_services=_parse_allowed_services(
                os.environ.get("RAG_API_ALLOWED_INTERNAL_SERVICES")
            ),
            hmac_max_skew_seconds=_parse_env_int(
                "RAG_API_HMAC_MAX_SKEW_SECONDS", DEFAULT_HMAC_MAX_SKEW_SECONDS
            ),
            hmac_replay_ttl_seconds=_parse_env_int(
                "RAG_API_HMAC_REPLAY_TTL_SECONDS", DEFAULT_HMAC_REPLAY_TTL_SECONDS
            ),
            max_multipart_overhead_bytes=_parse_env_int(
                "RAG_API_MAX_MULTIPART_OVERHEAD_BYTES",
                DEFAULT_MAX_MULTIPART_OVERHEAD_BYTES,
            ),
            host=os.environ.get("RAG_API_HOST", DEFAULT_API_HOST),
            port=_parse_env_int("RAG_API_PORT", DEFAULT_API_PORT),
            log_level=os.environ.get("RAG_API_LOG_LEVEL", DEFAULT_API_LOG_LEVEL),
        )
