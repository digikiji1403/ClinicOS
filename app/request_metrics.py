import asyncio
import hashlib
import json
from time import perf_counter

from app.database import record_request_metric


class RequestMetricsMiddleware:
    """Small ASGI middleware for local latency measurements without raw prompt storage."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = perf_counter()
        body = bytearray()
        status_code = 500
        completed = False

        async def tracked_receive():
            message = await receive()
            if message["type"] == "http.request" and len(body) < 16384:
                body.extend(message.get("body", b"")[: 16384 - len(body)])
            return message

        async def tracked_send(message):
            nonlocal status_code, completed
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                completed = True
            await send(message)

        try:
            await self.app(scope, tracked_receive, tracked_send)
        finally:
            elapsed_ms = (perf_counter() - started) * 1000
            raw_body = bytes(body)
            fingerprint = None
            if raw_body and len(raw_body) <= 16384 and scope.get("path") in {
                "/agent/parse", "/agent/parse/json", "/agent/profile"
            }:
                try:
                    payload = json.loads(raw_body)
                    message = payload.get("message") if isinstance(payload, dict) else None
                    if isinstance(message, str):
                        fingerprint = hashlib.sha256(message.strip().encode("utf-8")).hexdigest()[:16]
                except (UnicodeDecodeError, json.JSONDecodeError):
                    pass

            try:
                await asyncio.to_thread(
                    record_request_metric,
                    scope.get("method", "UNKNOWN"),
                    scope.get("path", "/"),
                    status_code,
                    elapsed_ms,
                    len(raw_body),
                    fingerprint,
                )
            except Exception:
                # Telemetry must never break the API response.
                pass
