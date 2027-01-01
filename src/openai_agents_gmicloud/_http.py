"""Internal HTTP error mapping, lifecycle management, bounded reads, and SSE parsing."""

from __future__ import annotations

import asyncio
import codecs
import json
import math
from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Any

import httpx
import openai

from ._config import MAX_ERROR_BODY_BYTES, redact_credentials
from .exceptions import (
    GMIAPIError,
    GMIAuthError,
    GMICloudError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIStreamError,
    GMITransportError,
)


def _get_running_loop_or_none() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def validate_http_client(http_client: Any) -> None:
    """Reject caller-supplied HTTP clients configured to follow redirects automatically."""
    if getattr(http_client, "follow_redirects", False):
        raise GMIConfigError(
            "Custom http_client must have follow_redirects=False to prevent leaking "
            "Authorization or X-Organization-ID headers across redirects."
        )


class _ManagedAsyncHTTPClient:
    """Manages an owned or caller-supplied httpx.AsyncClient with event-loop awareness.

    When owned, automatically recreates the underlying ``httpx.AsyncClient`` if it
    has been closed or if execution moves to a different ``asyncio`` event loop
    (such as across repeated ``Runner.run_sync()`` or ``asyncio.run()`` calls).
    Always disables automatic redirect following on owned clients.
    """

    def __init__(
        self,
        *,
        timeout: float,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if http_client is not None:
            validate_http_client(http_client)
        self._timeout = timeout
        self._external_client: httpx.AsyncClient | None = http_client
        self._owned_client: httpx.AsyncClient | None = None
        self._bound_loop: asyncio.AbstractEventLoop | None = None

    @property
    def owns_client(self) -> bool:
        return self._external_client is None

    def get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client

        current_loop = _get_running_loop_or_none()
        needs_new = (
            self._owned_client is None
            or self._owned_client.is_closed
            or (self._bound_loop is not None and self._bound_loop.is_closed())
            or (
                current_loop is not None
                and self._bound_loop is not None
                and self._bound_loop is not current_loop
            )
        )
        if needs_new:
            self._owned_client = httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=False,
            )
            self._bound_loop = current_loop
        elif self._bound_loop is None and current_loop is not None:
            self._bound_loop = current_loop

        assert self._owned_client is not None
        return self._owned_client

    async def aclose(self) -> None:
        if self._owned_client is None:
            return
        client = self._owned_client
        bound_loop = self._bound_loop
        self._owned_client = None
        self._bound_loop = None
        if client.is_closed:
            return
        current_loop = _get_running_loop_or_none()
        if bound_loop is not None and (
            bound_loop.is_closed()
            or (current_loop is not None and bound_loop is not current_loop)
        ):
            return
        await client.aclose()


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
                return parsed if math.isfinite(parsed) and parsed >= 0 else None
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
    request_id = _extract_request_id(headers)
    if request_id is not None:
        request_id = redact_credentials(request_id, secrets=secrets)

    if 300 <= status_code < 400:
        return GMITransportError(
            f"{service} refused redirect (HTTP {status_code}).",
            status_code=status_code,
            request_id=request_id,
        )

    detail = _extract_error_detail(body_bytes)
    safe_detail = redact_credentials(detail, secrets=secrets)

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
    stream: bool = False,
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

    if stream:
        raw_msg = str(exc).strip()
        safe_msg = redact_credentials(raw_msg, secrets=secrets)
        exc_name = type(exc).__name__
        detail = f": {safe_msg}" if safe_msg else "."
        return GMIStreamError(f"{service} stream error ({exc_name}){detail}")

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


async def request_json_bounded(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    timeout: float,
    secrets: Iterable[str | None],
    service: str,
    context: str,
    json_body: Any | None = None,
) -> tuple[Any, httpx.Headers]:
    """Send an HTTP request with redirect refusal, 64 KiB error reads, and strict JSON."""
    request_kwargs: dict[str, Any] = {
        "headers": headers,
        "follow_redirects": False,
        "timeout": timeout,
    }
    if json_body is not None:
        request_kwargs["json"] = json_body

    try:
        async with client.stream(method, url, **request_kwargs) as response:
            if 300 <= response.status_code < 400:
                raise map_http_status_error(
                    response.status_code,
                    b"",
                    headers=dict(response.headers),
                    secrets=secrets,
                    service=service,
                ) from None

            if response.status_code < 200 or response.status_code >= 300:
                error_bytes = await read_bounded_error_body(response)
                raise map_http_status_error(
                    response.status_code,
                    error_bytes,
                    headers=dict(response.headers),
                    secrets=secrets,
                    service=service,
                ) from None

            body_bytes = await response.aread()
            resp_headers = response.headers
    except GMICloudError:
        raise
    except httpx.HTTPError as exc:
        raise map_transport_error(exc, secrets=secrets, service=service) from None

    parsed = decode_strict_json(body_bytes, context=context)
    return parsed, resp_headers


def _drain_sse_lines(buffer: str, *, final: bool) -> tuple[list[str], str]:
    """Split SSE lines supporting CRLF, LF, and CR-only line endings across chunk boundaries."""
    lines: list[str] = []
    start = 0
    length = len(buffer)
    i = 0
    while i < length:
        ch = buffer[i]
        if ch == "\n":
            lines.append(buffer[start:i])
            i += 1
            start = i
        elif ch == "\r":
            if i + 1 < length:
                lines.append(buffer[start:i])
                i += 2 if buffer[i + 1] == "\n" else 1
                start = i
            elif final:
                lines.append(buffer[start:i])
                i += 1
                start = i
            else:
                # Hold a trailing CR in case the next chunk starts with LF.
                break
        else:
            i += 1

    remainder = buffer[start:]
    if final and remainder:
        lines.append(remainder)
        remainder = ""
    return lines, remainder


async def iter_sse_events_from_bytes(
    byte_chunks: AsyncIterator[bytes],
    *,
    context: str = "GMI Router stream",
) -> AsyncIterator[tuple[str | None, str]]:
    """Incrementally decode strict UTF-8 byte chunks into ``(event_name, data)`` SSE pairs.

    Implements WHATWG SSE framing: ``\\r\\n``, ``\\n``, and ``\\r`` line endings, stripping
    at most one leading ASCII space after ``:``, and dispatching events even when ``data:``
    is empty or omitted (such as ``event: error\\n\\n``).
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    line_buffer = ""
    current_event: str | None = None
    data_lines: list[str] = []
    saw_data = False
    is_first_decoded = True

    def _consume_line(line: str) -> tuple[str | None, str] | None:
        nonlocal current_event, data_lines, saw_data
        if line == "":
            if saw_data or current_event is not None:
                event = (current_event, "\n".join(data_lines))
                current_event = None
                data_lines = []
                saw_data = False
                return event
            return None

        if line.startswith(":"):
            return None

        field_name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]

        if field_name == "event":
            current_event = value.strip() or None
        elif field_name == "data":
            data_lines.append(value)
            saw_data = True
        return None

    async for raw_chunk in byte_chunks:
        if not raw_chunk:
            continue
        try:
            decoded = decoder.decode(raw_chunk, final=False)
        except UnicodeDecodeError:
            raise GMIInvalidResponseError(f"{context} emitted invalid UTF-8 bytes.") from None

        if is_first_decoded and decoded:
            is_first_decoded = False
            if decoded.startswith("\ufeff"):
                decoded = decoded[1:]

        line_buffer += decoded
        lines, line_buffer = _drain_sse_lines(line_buffer, final=False)
        for line in lines:
            event = _consume_line(line)
            if event is not None:
                yield event

    try:
        tail = decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        raise GMIInvalidResponseError(f"{context} ended with incomplete UTF-8 bytes.") from None

    if is_first_decoded and tail.startswith("\ufeff"):
        tail = tail[1:]

    line_buffer += tail
    lines, _ = _drain_sse_lines(line_buffer, final=True)
    for line in lines:
        event = _consume_line(line)
        if event is not None:
            yield event

    if saw_data or current_event is not None:
        yield (current_event, "\n".join(data_lines))
