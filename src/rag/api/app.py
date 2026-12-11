"""FastAPI application factory, lifecycle management, and health endpoints."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
from typing import Any, Callable, Optional

from fastapi import FastAPI, Request
from fastapi.openapi.utils import get_openapi

from src.rag.api.config import ApiSettings
from src.rag.api.errors import ServiceUnavailableError, register_exception_handlers
from src.rag.api.routes_ingestion import router as ingestion_router
from src.rag.api.schemas import HealthLiveResponse, HealthReadyResponse
from src.rag.ingestion.file_storage import BaseStagingStore, LocalStagingStore
from src.rag.ingestion.jobs import IngestionJobRepository
from src.rag.ingestion.models import IngestionConfig, load_ingestion_storage_config
from src.rag.storage.connection import (
    StorageConfig,
    check_connection,
    create_connection_pool,
)

logger = logging.getLogger(__name__)


def _probe_db_connection(app: FastAPI) -> bool:
    checker: Optional[Callable[[], bool]] = getattr(app.state, "db_health_check", None)
    if checker is not None:
        return bool(checker())

    pool = getattr(app.state, "pool", None)
    if pool is not None:
        try:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
            return True
        except Exception as exc:
            logger.warning("Readiness DB pool probe failed: %s", exc)
            return False

    storage_config: Optional[StorageConfig] = getattr(app.state, "storage_config", None)
    if storage_config is None:
        return False
    try:
        return bool(check_connection(storage_config))
    except Exception as exc:
        logger.warning("Readiness DB connection check failed: %s", exc)
        return False


def _probe_staging_writable(app: FastAPI) -> bool:
    staging_store: Optional[BaseStagingStore] = getattr(app.state, "staging_store", None)
    if staging_store is None:
        return False
    try:
        return bool(staging_store.check_writable())
    except Exception as exc:
        logger.warning("Readiness staging check failed: %s", exc)
        return False


def create_app(
    *,
    settings: Optional[ApiSettings] = None,
    ingestion_config: Optional[IngestionConfig] = None,
    storage_config: Optional[StorageConfig] = None,
    pool: Optional[Any] = None,
    repo: Optional[Any] = None,
    staging_store: Optional[BaseStagingStore] = None,
    db_health_check: Optional[Callable[[], bool]] = None,
    manage_lifecycle: Optional[bool] = None,
) -> FastAPI:
    """Construct the M9 Document Ingestion FastAPI application."""
    resolved_settings = settings if settings is not None else ApiSettings.from_env()
    resolved_ingestion = (
        ingestion_config if ingestion_config is not None else IngestionConfig.from_env()
    )
    resolved_storage = (
        storage_config
        if storage_config is not None
        else (
            load_ingestion_storage_config()
            if pool is None and repo is None and db_health_check is None
            else None
        )
    )
    resolved_staging = (
        staging_store
        if staging_store is not None
        else LocalStagingStore(resolved_ingestion.staging_dir)
    )

    should_manage_pool = (
        manage_lifecycle if manage_lifecycle is not None else (pool is None and repo is None)
    )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        created_pool: Optional[Any] = None
        if should_manage_pool:
            assert resolved_storage is not None
            created_pool = create_connection_pool(resolved_storage)
            app_instance.state.pool = created_pool
            app_instance.state.repo = IngestionJobRepository(
                resolved_storage,
                pool=created_pool,
            )
        try:
            yield
        finally:
            if created_pool is not None:
                created_pool.close()

    enable_docs = resolved_settings.env == "development"
    app = FastAPI(
        title="Customer Support RAG Document Ingestion API",
        version="0.9.0",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
        lifespan=lifespan,
    )

    if enable_docs:

        def _custom_openapi() -> dict[str, Any]:
            if app.openapi_schema is not None:
                return app.openapi_schema
            schema = get_openapi(
                title=app.title,
                version=app.version,
                routes=app.routes,
            )
            components = schema.setdefault("components", {})
            security_schemes = components.setdefault("securitySchemes", {})
            security_schemes["BearerServiceToken"] = {
                "type": "http",
                "scheme": "bearer",
                "description": "Internal service token matching RAG_API_SERVICE_TOKEN.",
            }
            security_schemes["InternalServiceTokenHeader"] = {
                "type": "apiKey",
                "in": "header",
                "name": "X-Internal-Service-Token",
                "description": "Alternative internal service token header matching RAG_API_SERVICE_TOKEN.",
            }
            for path_str, path_item in schema.get("paths", {}).items():
                if not path_str.startswith("/v1/ingestion/"):
                    continue
                for op in path_item.values():
                    if isinstance(op, dict):
                        op["security"] = [
                            {"BearerServiceToken": []},
                            {"InternalServiceTokenHeader": []},
                        ]
            app.openapi_schema = schema
            return schema

        app.openapi = _custom_openapi  # type: ignore[method-assign]

    app.state.settings = resolved_settings
    app.state.ingestion_config = resolved_ingestion
    app.state.storage_config = resolved_storage
    app.state.pool = pool
    app.state.repo = repo
    app.state.staging_store = resolved_staging
    app.state.db_health_check = db_health_check

    register_exception_handlers(app)
    app.include_router(ingestion_router)

    @app.get("/health/live", response_model=HealthLiveResponse, tags=["health"])
    async def health_live() -> HealthLiveResponse:
        return HealthLiveResponse(status="alive")

    @app.get("/health/ready", response_model=HealthReadyResponse, tags=["health"])
    def health_ready(request: Request) -> HealthReadyResponse:
        db_ok = _probe_db_connection(request.app)
        staging_ok = _probe_staging_writable(request.app)
        if not db_ok or not staging_ok:
            raise ServiceUnavailableError(
                "Document ingestion API dependencies are not ready.",
                details={
                    "db": "ok" if db_ok else "error",
                    "staging_writable": staging_ok,
                },
            )
        return HealthReadyResponse(
            status="ready",
            db="ok",
            staging_writable=True,
        )

    return app


__all__ = ["create_app"]
