"""Bounded-memory ASGI middleware for HMAC-SHA256 verification and upload caps."""

from __future__ import annotations

import hashlib
import json
import tempfile
from typing import Any, Awaitable, Callable, MutableMapping, Optional

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers

from src.rag.api.auth import (
    validate_hmac_pre_body_headers,
    verify_hmac_signature_and_replay,
)
from src.rag.api.config import ApiSettings
from src.rag.api.errors import ApiError, PayloadTooLargeError, build_error_envelope
from src.rag.ingestion.models import IngestionConfig

ASGIReceive = Callable[[], Awaitable[MutableMapping[str, Any]]]
ASGISend = Callable[[MutableMapping[str, Any]], Awaitable[None]]
ASGIApp = Callable[
    [MutableMapping[str, Any], ASGIReceive, ASGISend],
    Awaitable[None],
]

_SPOOLED_MEMORY_LIMIT_BYTES = 1_048_576
_REPLAY_CHUNK_SIZE_BYTES = 65_536


def _is_protected_ingestion_path(path: str) -> bool:
    return path == "/v1/ingestion" or path.startswith("/v1/ingestion/")


async def _send_json_error(send: ASGISend, exc: ApiError) -> None:
    payload = json.dumps(
        build_error_envelope(exc.code, exc.message, exc.details)
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": exc.status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode("ascii")),
            ],
        }
    )
    await send(
        {
            "type": "http.response.body",
            "body": payload,
            "more_body": False,
        }
    )


class HmacIngestionMiddleware:
    """Verify HMAC-SHA256 signatures over exact raw request bytes with bounded RAM.

    Starlette/FastAPI parses multipart form data before endpoint dependencies run,
    so HMAC hashing and single-use replay protection must execute in raw ASGI
    middleware before ``request.form()`` consumes the request stream.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        fastapi_app: Optional[Any] = None,
    ) -> None:
        self.app = app
        self._fastapi_app = fastapi_app

    async def __call__(
        self,
        scope: MutableMapping[str, Any],
        receive: ASGIReceive,
        send: ASGISend,
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        if not _is_protected_ingestion_path(path):
            await self.app(scope, receive, send)
            return

        app_instance = scope.get("app") or self._fastapi_app
        state = getattr(app_instance, "state", None)
        settings: ApiSettings = (
            getattr(state, "settings", None) or ApiSettings.from_env()
        )
        ingestion_config: IngestionConfig = (
            getattr(state, "ingestion_config", None) or IngestionConfig.from_env()
        )
        replay_store = getattr(state, "replay_store", None)

        require_hmac = settings.auth_required or settings.env != "development"
        headers = Headers(scope=scope)
        service_id = ""
        req_ts = 0
        request_id = ""
        signature = ""
        if require_hmac:
            try:
                service_id, req_ts, request_id, signature = validate_hmac_pre_body_headers(
                    headers, settings
                )
            except ApiError as exc:
                await _send_json_error(send, exc)
                return

        max_body_bytes = (
            ingestion_config.max_file_bytes + settings.max_multipart_overhead_bytes
        )
        raw_content_length = headers.get("content-length")
        if raw_content_length is not None:
            try:
                declared_length = int(raw_content_length.strip())
            except ValueError:
                declared_length = -1
            if declared_length > max_body_bytes:
                await _send_json_error(
                    send,
                    PayloadTooLargeError(
                        f"Request body exceeds maximum allowed size of {max_body_bytes} bytes."
                    ),
                )
                return

        spooled = tempfile.SpooledTemporaryFile(
            max_size=_SPOOLED_MEMORY_LIMIT_BYTES,
            mode="w+b",
        )
        try:
            hasher = hashlib.sha256()
            total_bytes = 0
            saw_disconnect = False

            while True:
                message = await receive()
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    saw_disconnect = True
                    break
                if msg_type != "http.request":
                    continue

                chunk = message.get("body", b"")
                if chunk:
                    total_bytes += len(chunk)
                    if total_bytes > max_body_bytes:
                        await _send_json_error(
                            send,
                            PayloadTooLargeError(
                                f"Request body exceeds maximum allowed size of {max_body_bytes} bytes."
                            ),
                        )
                        return
                    hasher.update(chunk)
                    if total_bytes > _SPOOLED_MEMORY_LIMIT_BYTES:
                        await run_in_threadpool(spooled.write, chunk)
                    else:
                        spooled.write(chunk)

                if not message.get("more_body", False):
                    break

            body_sha256 = hasher.hexdigest()
            method = str(scope.get("method", "GET")).upper()

            if require_hmac:
                try:
                    await run_in_threadpool(
                        verify_hmac_signature_and_replay,
                        service_id=service_id,
                        timestamp=req_ts,
                        request_id=request_id,
                        method=method,
                        path=path,
                        body_sha256=body_sha256,
                        signature=signature,
                        settings=settings,
                        replay_store=replay_store,
                    )
                except ApiError as exc:
                    await _send_json_error(send, exc)
                    return

            if total_bytes > _SPOOLED_MEMORY_LIMIT_BYTES:
                await run_in_threadpool(spooled.seek, 0)
            else:
                spooled.seek(0)

            scope_state = scope.setdefault("state", {})
            if require_hmac:
                scope_state["hmac_verified"] = True
                scope_state["service_id"] = service_id
                scope_state["request_id"] = request_id

            bytes_replayed = 0
            eof_dispatched = False

            async def replay_receive() -> MutableMapping[str, Any]:
                nonlocal bytes_replayed, eof_dispatched
                if eof_dispatched:
                    if saw_disconnect:
                        return {"type": "http.disconnect"}
                    return await receive()

                if total_bytes == 0:
                    eof_dispatched = True
                    return {
                        "type": "http.request",
                        "body": b"",
                        "more_body": False,
                    }

                if total_bytes > _SPOOLED_MEMORY_LIMIT_BYTES:
                    chunk = await run_in_threadpool(
                        spooled.read, _REPLAY_CHUNK_SIZE_BYTES
                    )
                else:
                    chunk = spooled.read(_REPLAY_CHUNK_SIZE_BYTES)

                bytes_replayed += len(chunk)
                more = bytes_replayed < total_bytes and bool(chunk)
                if not more:
                    eof_dispatched = True
                return {
                    "type": "http.request",
                    "body": chunk,
                    "more_body": more,
                }

            await self.app(scope, replay_receive, send)
        finally:
            spooled.close()


__all__ = ["HmacIngestionMiddleware"]
