"""Internal HTTP error mapping, bounded reads, and strict JSON decoding helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from typing import Any

import httpx
import openai

from ._config import MAX_ERROR_BODY_BYTES, redact_credentials
from .exceptions import (
    GMIAPIError,
    GMIAuthError,
    GMICloudError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMITransportError,
)


def _extract_error_detail(raw_body: bytes) -> str:
    """Extract a concise error message from a bounded HTTP error response body."""
    if not raw_body:
        return ""

    bounded = raw_body[:MAX_ERROR_BODY_BYTES]
    text = bounded.decode("utf-8", errors="replace").strip()
    if not text:
        return ""

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text[:512]

    if isinstance(parsed, dict):
        error_obj = parsed.get("error")
        if isinstance(error_obj, dict):
            msg = error_obj.get("message")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:512]
        elif isinstance(error_obj, str) and error_obj.strip():
            return error_obj.strip()[:512]

        for key in ("message", "detail"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:512]

    return text[:512]


def _parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                parsed = float(value.strip())
                return parsed if parsed >= 0 else None
            except ValueError:
                return None
    return None


def _extract_request_id(headers: Mapping[str, str] | None) -> str | None:
    if not headers:
        return None
    for target in ("x-request-id", "x-recommendation-id", "request-id"):
        for key, value in headers.items():
            if key.lower() == target and value.strip():
                return value.strip()
    return None


def map_http_status_error(
    status_code: int,
    body_bytes: bytes,
    *,
    headers: Mapping[str, str] | None = None,
    secrets: Iterable[str | None] = (),
    service: str = "GMI Cloud API",
) -> GMICloudError:
    """Convert an HTTP error status and bounded body into a scrubbed GMICloudError."""
    detail = _extract_error_detail(body_bytes)
    safe_detail = redact_credentials(detail, secrets=secrets)
    request_id = _extract_request_id(headers)
    if request_id is not None:
        request_id = redact_credentials(request_id, secrets=secrets)

    base_msg = f"{service} returned HTTP {status_code}"
    message = f"{base_msg}: {safe_detail}" if safe_detail else f"{base_msg}."

    if status_code in (401, 403):
        return GMIAuthError(message, status_code=status_code, request_id=request_id)
    if status_code == 429:
        retry_after = _parse_retry_after(headers)
        return GMIRateLimitError(
            message,
            status_code=status_code,
            request_id=request_id,
            retry_after=retry_after,
        )
    return GMIAPIError(message, status_code=status_code, request_id=request_id)


def map_transport_error(
    exc: Exception,
    *,
    secrets: Iterable[str | None] = (),
    service: str = "GMI Cloud API",
) -> GMITransportError:
    """Convert a transport exception into a scrubbed GMITransportError."""
    raw_msg = str(exc).strip()
    safe_msg = redact_credentials(raw_msg, secrets=secrets)
    exc_name = type(exc).__name__
    if safe_msg:
        message = f"{service} transport error ({exc_name}): {safe_msg}"
    else:
        message = f"{service} transport error ({exc_name})."
    return GMITransportError(message)


def map_openai_error(
    exc: openai.APIError,
    *,
    secrets: Iterable[str | None] = (),
    service: str = "GMI Cloud Inference Engine",
) -> GMICloudError:
    """Convert an openai SDK exception into a scrubbed GMICloudError."""
    if isinstance(exc, openai.APIStatusError):
        headers: dict[str, str] = {}
        raw_body = b""
        response = getattr(exc, "response", None)
        if response is not None:
            raw_headers = getattr(response, "headers", None)
            if raw_headers is not None:
                headers = {str(k): str(v) for k, v in raw_headers.items()}
            try:
                content = getattr(response, "content", b"")
                if isinstance(content, (bytes, bytearray)):
                    raw_body = bytes(content[:MAX_ERROR_BODY_BYTES])
            except Exception:
                raw_body = b""

        if not raw_body:
            raw_body = str(exc).encode("utf-8", errors="replace")[:MAX_ERROR_BODY_BYTES]

        return map_http_status_error(
            exc.status_code,
            raw_body,
            headers=headers,
            secrets=secrets,
            service=service,
        )

    return map_transport_error(exc, secrets=secrets, service=service)


async def read_bounded_error_body(response: httpx.Response) -> bytes:
    """Read at most MAX_ERROR_BODY_BYTES from an httpx response without unbounded buffering."""
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.aiter_bytes():
        if not chunk:
            continue
        remaining = MAX_ERROR_BODY_BYTES - total
        if remaining <= 0:
            break
        if len(chunk) > remaining:
            chunks.append(chunk[:remaining])
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def decode_strict_json(raw_bytes: bytes, *, context: str) -> Any:
    """Decode UTF-8 and JSON strictly, raising GMIInvalidResponseError on any failure."""
    try:
        text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise GMIInvalidResponseError(
            f"{context} returned invalid UTF-8 response bytes."
        ) from None

    if not text.strip():
        raise GMIInvalidResponseError(f"{context} returned an empty response body.")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        raise GMIInvalidResponseError(f"{context} returned malformed JSON.") from None
