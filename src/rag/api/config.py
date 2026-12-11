"""Configuration for the M9 HTTP document ingestion API (`RAG_API_*`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from src.rag.ingestion.exceptions import IngestionConfigError
from src.rag.ingestion.models import _parse_env_bool, _parse_env_int

DEFAULT_API_ENV = "production"
DEFAULT_API_AUTH_REQUIRED = True
DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8002
DEFAULT_API_LOG_LEVEL = "INFO"

VALID_API_ENVS = frozenset({"production", "development"})
VALID_API_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


@dataclass(frozen=True)
class ApiSettings:
    """Validated HTTP ingestion API settings with production fail-closed checks."""

    env: str = DEFAULT_API_ENV
    auth_required: bool = DEFAULT_API_AUTH_REQUIRED
    service_token: Optional[str] = field(default=None, repr=False)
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

        if normalized_env != "development" and not self.auth_required:
            raise IngestionConfigError(
                "RAG_API_AUTH_REQUIRED cannot be false when RAG_API_ENV=production"
            )
        if self.auth_required and cleaned_token is None:
            raise IngestionConfigError(
                "RAG_API_SERVICE_TOKEN must be set when RAG_API_AUTH_REQUIRED=true"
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
        return (
            f"ApiSettings(env={self.env!r}, auth_required={self.auth_required}, "
            f"service_token={token_mask!r}, host={self.host!r}, port={self.port}, "
            f"log_level={self.log_level!r})"
        )

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Load API settings exclusively from `RAG_API_*` environment variables."""
        return cls(
            env=os.environ.get("RAG_API_ENV", DEFAULT_API_ENV),
            auth_required=_parse_env_bool(
                "RAG_API_AUTH_REQUIRED", DEFAULT_API_AUTH_REQUIRED
            ),
            service_token=os.environ.get("RAG_API_SERVICE_TOKEN"),
            host=os.environ.get("RAG_API_HOST", DEFAULT_API_HOST),
            port=_parse_env_int("RAG_API_PORT", DEFAULT_API_PORT),
            log_level=os.environ.get("RAG_API_LOG_LEVEL", DEFAULT_API_LOG_LEVEL),
        )
