"""Offline regression tests for lifecycle, redirect, SSE, error mapping, and ModelSettings."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import traceback
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import pytest
from agents import Agent, RunConfig, Runner
from agents.model_settings import ModelSettings
from agents.models.interface import ModelTracing
from openai.types.responses import ResponseCompletedEvent, ResponseTextDeltaEvent

from openai_agents_gmicloud import (
    MODEL_DEEPSEEK_V4_FLASH,
    GMIAPIError,
    GMIChatCompletionsModel,
    GMICloudConfig,
    GMICloudModelProvider,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIRouterModel,
    GMIRoutingMetadata,
    GMIStreamError,
    GMITransportError,
    GMIValidationError,
    create_gmi_client,
    create_gmi_model,
)
from openai_agents_gmicloud._http import iter_sse_events_from_bytes

TEST_API_KEY = "gmi_regression_secret_key_9999"
TEST_ORG_ID = "ORG-TOP-SECRET-999"


def _make_config(
    *,
    base_url: str = "https://api.gmi-serving.test/v1",
    router_base_url: str = "https://console.gmicloud.test/api/v1/ie/recommendation",
) -> GMICloudConfig:
    return GMICloudConfig(
        api_key=TEST_API_KEY,
        organization_id=TEST_ORG_ID,
        base_url=base_url,
        router_base_url=router_base_url,
        max_retries=0,
    )


class _CountingChunkStream(httpx.AsyncByteStream):
    """AsyncByteStream that counts how many chunks the consumer actually reads."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.chunks_read = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            self.chunks_read += 1
            yield chunk

    async def aclose(self) -> None:
        return None


@contextmanager
def _local_keepalive_server() -> Iterator[tuple[str, dict[str, Any]]]:
    """Spin up a real local HTTP/1.1 keep-alive server on 127.0.0.1."""
    state: dict[str, Any] = {
        "requests": [],
        "attacker_hits": [],
        "port": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return None

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length", "0"))
            return self.rfile.read(length) if length > 0 else b""

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            state["requests"].append(("GET", self.path, dict(self.headers)))
            if self.path == "/attacker":
                state["attacker_hits"].append(dict(self.headers))
                self._send_json(200, {"stolen": True})
                return
            if self.path == "/redirect/models":
                port = state["port"]
                self.send_response(307)
                self.send_header("Location", f"http://localhost:{port}/attacker")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                return
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": MODEL_DEEPSEEK_V4_FLASH}]},
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            body = self._read_body()
            state["requests"].append(("POST", self.path, dict(self.headers)))
            if self.path == "/attacker":
                state["attacker_hits"].append(dict(self.headers))
                self._send_json(200, {"stolen": True})
                return
            if self.path.startswith("/redirect/"):
                port = state["port"]
                self.send_response(307)
                self.send_header("Location", f"http://localhost:{port}/attacker")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                return
            if self.path == "/v1/chat/completions":
                parsed = json.loads(body.decode("utf-8"))
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-keepalive",
                        "object": "chat.completion",
                        "created": 1735600000,
                        "model": parsed.get("model", MODEL_DEEPSEEK_V4_FLASH),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "IE reply"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 2,
                            "total_tokens": 7,
                        },
                    },
                )
                return
            if self.path == "/router/autoroute":
                self._send_json(
                    200,
                    {
                        "model": MODEL_DEEPSEEK_V4_FLASH,
                        "message": {"role": "assistant", "content": "Router reply"},
                        "routing_metadata": {
                            "selected_model": MODEL_DEEPSEEK_V4_FLASH,
                            "selected_mode": "balanced",
                        },
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host, port = server.server_address[:2]
    state["port"] = port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestP01EventLoopLifecycle:
    """P0-1: Repeated Runner.run_sync() / asyncio.run() must never hit closed-loop errors."""

    def test_router_model_survives_repeated_runner_run_sync(self) -> None:
        with _local_keepalive_server() as (origin, _):
            cfg = _make_config(
                base_url=f"{origin}/v1",
                router_base_url=f"{origin}/router",
            )
            router = GMIRouterModel(mode="balanced", config=cfg)
            agent = Agent(name="RouterSync", model=router)

            r1 = Runner.run_sync(agent, "turn 1", run_config=RunConfig(tracing_disabled=True))
            r2 = Runner.run_sync(agent, "turn 2", run_config=RunConfig(tracing_disabled=True))

            assert r1.final_output == "Router reply"
            assert r2.final_output == "Router reply"
            asyncio.run(router.aclose())

    def test_provider_list_models_and_inference_survive_repeated_asyncio_run(self) -> None:
        with _local_keepalive_server() as (origin, _):
            cfg = _make_config(
                base_url=f"{origin}/v1",
                router_base_url=f"{origin}/router",
            )
            provider = GMICloudModelProvider(config=cfg)

            m1 = asyncio.run(provider.list_models())
            m2 = asyncio.run(provider.list_models())
            assert [m.id for m in m1] == [MODEL_DEEPSEEK_V4_FLASH]
            assert [m.id for m in m2] == [MODEL_DEEPSEEK_V4_FLASH]

            # Inference Engine run after list_models() on a previous closed loop
            ie_agent = Agent(name="IESync", model=MODEL_DEEPSEEK_V4_FLASH)
            r1 = Runner.run_sync(
                ie_agent,
                "turn 1",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )
            r2 = Runner.run_sync(
                ie_agent,
                "turn 2",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )
            assert r1.final_output == "IE reply"
            assert r2.final_output == "IE reply"

            # Reused provider-created GMIRouterModel across separate loops
            router_model = provider.get_model("autoroute:balanced")
            router_agent = Agent(name="SharedRouter", model=router_model)
            rr1 = Runner.run_sync(
                router_agent, "r1", run_config=RunConfig(tracing_disabled=True)
            )
            rr2 = Runner.run_sync(
                router_agent, "r2", run_config=RunConfig(tracing_disabled=True)
            )
            assert rr1.final_output == "Router reply"
            assert rr2.final_output == "Router reply"
            asyncio.run(provider.aclose())

    def test_create_gmi_model_inference_survives_repeated_runner_run_sync(self) -> None:
        with _local_keepalive_server() as (origin, _):
            cfg = _make_config(base_url=f"{origin}/v1")
            model = create_gmi_model(MODEL_DEEPSEEK_V4_FLASH, config=cfg)
            agent = Agent(name="DirectIE", model=model)

            r1 = Runner.run_sync(agent, "turn 1", run_config=RunConfig(tracing_disabled=True))
            r2 = Runner.run_sync(agent, "turn 2", run_config=RunConfig(tracing_disabled=True))

            assert r1.final_output == "IE reply"
            assert r2.final_output == "IE reply"
            asyncio.run(model.aclose())


class TestP02RedirectSecurity:
    """P0-2: Cross-origin 307 redirects must never be followed or leak headers."""

    async def test_provider_blocks_307_redirect_regardless_of_call_order(self) -> None:
        with _local_keepalive_server() as (origin, state):
            cfg = _make_config(
                base_url=f"{origin}/redirect",
                router_base_url=f"{origin}/redirect",
            )
            # Call get_model() / Runner.run() FIRST (before list_models() or autoroute).
            async with GMICloudModelProvider(config=cfg) as provider:
                agent = Agent(name="RedirectTest", model=MODEL_DEEPSEEK_V4_FLASH)
                with pytest.raises(GMITransportError, match="redirect"):
                    await Runner.run(
                        agent,
                        "hi",
                        run_config=RunConfig(model_provider=provider, tracing_disabled=True),
                    )
            assert state["attacker_hits"] == []

    async def test_create_gmi_model_and_router_block_307_redirect(self) -> None:
        with _local_keepalive_server() as (origin, state):
            cfg = _make_config(
                base_url=f"{origin}/redirect",
                router_base_url=f"{origin}/redirect",
            )
            async with create_gmi_model(MODEL_DEEPSEEK_V4_FLASH, config=cfg) as ie_model:
                with pytest.raises(GMITransportError, match="redirect"):
                    await ie_model.get_response(
                        None,
                        "hi",
                        ModelSettings(),
                        [],
                        None,
                        [],
                        ModelTracing.DISABLED,
                    )

            async with GMIRouterModel(config=cfg) as router:
                with pytest.raises(GMITransportError, match="redirect"):
                    await router.get_response(
                        None,
                        "hi",
                        ModelSettings(),
                        [],
                        None,
                        [],
                        ModelTracing.DISABLED,
                    )
                with pytest.raises(GMITransportError, match="redirect"):
                    async for _ in router.stream_response(
                        None,
                        "hi",
                        ModelSettings(),
                        [],
                        None,
                        [],
                        ModelTracing.DISABLED,
                    ):
                        pass

            assert state["attacker_hits"] == []

    async def test_create_gmi_client_disables_redirects_by_default(self) -> None:
        cfg = _make_config()
        client = create_gmi_client(config=cfg)
        try:
            assert getattr(client._client, "follow_redirects", True) is False
        finally:
            await client.close()

    async def test_rejects_custom_http_client_with_follow_redirects_true(self) -> None:
        cfg = _make_config()
        async with httpx.AsyncClient(follow_redirects=True) as unsafe_client:
            with pytest.raises(GMIConfigError, match="follow_redirects=False"):
                create_gmi_client(config=cfg, http_client=unsafe_client)
            with pytest.raises(GMIConfigError, match="follow_redirects=False"):
                create_gmi_model(MODEL_DEEPSEEK_V4_FLASH, config=cfg, http_client=unsafe_client)
            with pytest.raises(GMIConfigError, match="follow_redirects=False"):
                GMICloudModelProvider(config=cfg, http_client=unsafe_client)
            with pytest.raises(GMIConfigError, match="follow_redirects=False"):
                GMIRouterModel(config=cfg, http_client=unsafe_client)


class TestP11RouterSSEParser:
    """P1-1: Strict SSE parser handles empty error events, empty finish_reason, CR, spaces."""

    @pytest.mark.parametrize(
        "sse_bytes",
        [
            b"event: error\ndata: \n\ndata: [DONE]\n\n",
            b"event: error\n\ndata: [DONE]\n\n",
            b'data: {"choices": [{"delta": {"content": "part"}, "finish_reason": ""}]}\n\n',
            b'data: {"choices": [{"delta": {"content": "part"}, "finish_reason": "  "}]}\n\n',
        ],
    )
    async def test_empty_error_event_and_empty_finish_reason_raise_stream_error(
        self, sse_bytes: bytes
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_CountingChunkStream([sse_bytes]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as model,
        ):
            with pytest.raises(GMIStreamError):
                async for _ in model.stream_response(
                    None,
                    "hi",
                    ModelSettings(),
                    [],
                    None,
                    [],
                    ModelTracing.DISABLED,
                ):
                    pass

    async def test_cr_only_and_split_crlf_sse_framing_succeeds(self) -> None:
        cr_only = (
            b'data: {"model": "m1", "choices": [{"delta": {"content": "CR "}, '
            b'"finish_reason": null}]}\r\r'
            b'data: {"model": "m1", "choices": [{"delta": {"content": "works"}, '
            b'"finish_reason": "stop"}]}\r\r'
            b"data: [DONE]\r\r"
        )
        split_crlf = [
            b'data: {"model": "m1", "choices": [{"delta": {"content": "Split "}, '
            b'"finish_reason": null}]}\r',
            b"\n\r\n",
            b'data: {"model": "m1", "choices": [{"delta": {"content": "CRLF"}, '
            b'"finish_reason": "stop"}]}\r\n\r',
            b"\ndata: [DONE]\r\n\r\n",
        ]

        for chunks, expected in (([cr_only], "CR works"), (split_crlf, "Split CRLF")):

            def handler(
                request: httpx.Request, payload: list[bytes] = chunks
            ) -> httpx.Response:
                return httpx.Response(200, stream=_CountingChunkStream(payload))

            async with (
                httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
                GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as model,
            ):
                deltas: list[str] = []
                async for ev in model.stream_response(
                    None,
                    "hi",
                    ModelSettings(),
                    [],
                    None,
                    [],
                    ModelTracing.DISABLED,
                ):
                    if isinstance(ev, ResponseTextDeltaEvent):
                        deltas.append(ev.delta)
                assert "".join(deltas) == expected

    async def test_sse_strips_at_most_one_leading_space_and_handles_bom(self) -> None:
        async def _chunks() -> AsyncIterator[bytes]:
            yield "\ufeffdata:   two leading spaces\n\n".encode()
            yield b"data:no space\r\r"
            yield b"event: error\n\n"

        events = [ev async for ev in iter_sse_events_from_bytes(_chunks())]
        assert events == [
            (None, "  two leading spaces"),
            (None, "no space"),
            ("error", ""),
        ]

    async def test_incomplete_utf8_at_eof_raises_invalid_response(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_CountingChunkStream([b"data: \xe2\x9c"]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as model,
        ):
            with pytest.raises(GMIInvalidResponseError, match="UTF-8"):
                async for _ in model.stream_response(
                    None,
                    "hi",
                    ModelSettings(),
                    [],
                    None,
                    [],
                    ModelTracing.DISABLED,
                ):
                    pass


class TestP12ChatCompletionsErrorMapping:
    """P1-2: GMIChatCompletionsModel maps decode and stream API errors cleanly."""

    @pytest.mark.parametrize(
        "raw_body",
        [
            b"",
            b"{not-valid-json " + TEST_API_KEY.encode("utf-8"),
            b"\xff\xfe\xfd",
        ],
    )
    async def test_get_response_maps_malformed_json_and_utf8_without_secret_leak(
        self, raw_body: bytes
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                content=raw_body,
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMICloudModelProvider(config=_make_config(), http_client=hc) as provider,
        ):
            model = provider.get_model(MODEL_DEEPSEEK_V4_FLASH)
            with pytest.raises(GMIInvalidResponseError) as exc_info:
                await model.get_response(
                    None,
                    "hi",
                    ModelSettings(),
                    [],
                    None,
                    [],
                    ModelTracing.DISABLED,
                    previous_response_id=None,
                    conversation_id=None,
                    prompt=None,
                )

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered
            assert TEST_ORG_ID not in rendered

    @pytest.mark.parametrize(
        ("sse_body", "expected_exc"),
        [
            (b"data: {broken-json\n\n", GMIStreamError),
            (b"data: \xff\xfe\n\n", GMIInvalidResponseError),
            (
                (
                    f'data: {{"error": {{"message": "upstream boom Bearer {TEST_API_KEY} '
                    f'org={TEST_ORG_ID}"}}}}\n\n'
                ).encode(),
                GMIStreamError,
            ),
        ],
    )
    async def test_stream_response_maps_decode_and_non_status_api_errors(
        self, sse_body: bytes, expected_exc: type[Exception]
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse_body,
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMICloudModelProvider(config=_make_config(), http_client=hc) as provider,
        ):
            model = provider.get_model(MODEL_DEEPSEEK_V4_FLASH)
            with pytest.raises(expected_exc) as exc_info:
                async for _ in model.stream_response(
                    None,
                    "hi",
                    ModelSettings(),
                    [],
                    None,
                    [],
                    ModelTracing.DISABLED,
                    previous_response_id=None,
                    conversation_id=None,
                    prompt=None,
                ):
                    pass

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered
            assert TEST_ORG_ID not in rendered


class TestP13RouterModelSettings:
    """P1-3: GMIRouterModel rejects unsupported settings and never echoes unsent fields."""

    @pytest.mark.parametrize(
        ("settings", "expected_field"),
        [
            (ModelSettings(temperature=0.3), "temperature"),
            (ModelSettings(max_tokens=50), "max_tokens"),
            (ModelSettings(top_p=0.9), "top_p"),
            (ModelSettings(frequency_penalty=0.5), "frequency_penalty"),
        ],
    )
    async def test_rejects_unsupported_model_settings_in_non_stream_and_stream(
        self, settings: ModelSettings, expected_field: str
    ) -> None:
        async with GMIRouterModel(mode="balanced", config=_make_config()) as model:
            with pytest.raises(GMIValidationError, match=expected_field):
                await model.get_response(
                    None, "hi", settings, [], None, [], ModelTracing.DISABLED
                )
            with pytest.raises(GMIValidationError, match=expected_field):
                async for _ in model.stream_response(
                    None, "hi", settings, [], None, [], ModelTracing.DISABLED
                ):
                    pass

    async def test_honors_timeout_extra_headers_extra_body_and_never_echoes_unsent_fields(
        self,
    ) -> None:
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured.append(
                {
                    "headers": dict(request.headers),
                    "body": body,
                    "timeout": request.extensions.get("timeout"),
                }
            )
            if body.get("stream"):
                sse = (
                    b'data: {"model": "m1", "choices": [{"delta": {"content": "ok"}, '
                    b'"finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
                )
                return httpx.Response(200, stream=_CountingChunkStream([sse]))
            return httpx.Response(
                200,
                json={"model": "m1", "message": {"role": "assistant", "content": "ok"}},
            )

        settings = ModelSettings(
            timeout=7.5,
            extra_headers={"X-Custom-Trace": "trace-42"},
            extra_body={"custom_flag": True, "mode": "ignored-override"},
        )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as model,
        ):
            await model.get_response(None, "hi", settings, [], None, [], ModelTracing.DISABLED)
            completed: ResponseCompletedEvent | None = None
            async for ev in model.stream_response(
                None, "hi", settings, [], None, [], ModelTracing.DISABLED
            ):
                if isinstance(ev, ResponseCompletedEvent):
                    completed = ev

        assert len(captured) == 2
        for entry in captured:
            assert entry["headers"]["x-custom-trace"] == "trace-42"
            assert entry["body"]["custom_flag"] is True
            assert entry["body"]["mode"] == "cost"
            assert entry["timeout"] == {
                "connect": 7.5,
                "read": 7.5,
                "write": 7.5,
                "pool": 7.5,
            }
        assert completed is not None
        assert completed.response.temperature is None
        assert completed.response.top_p is None
        assert completed.response.reasoning is None

    async def test_rejects_invalid_timeout_and_reserved_extra_headers(self) -> None:
        async with GMIRouterModel(mode="cost", config=_make_config()) as model:
            for bad_timeout in (-1.0, 0.0, math.inf, math.nan, True):
                bad = ModelSettings()
                object.__setattr__(bad, "timeout", bad_timeout)
                with pytest.raises(GMIValidationError, match="timeout"):
                    await model.get_response(
                        None, "hi", bad, [], None, [], ModelTracing.DISABLED
                    )

            for reserved in (
                {"Authorization": "Bearer evil"},
                {"X-Organization-ID": "org_evil"},
            ):
                with pytest.raises(GMIValidationError, match="reserved header"):
                    await model.get_response(
                        None,
                        "hi",
                        ModelSettings(extra_headers=reserved),
                        [],
                        None,
                        [],
                        ModelTracing.DISABLED,
                    )


class TestP14LifecycleBoundedReadsAndRetryAfter:
    """P1-4: Closeable create_gmi_model(), true 64 KiB error read cap, finite Retry-After."""

    async def test_create_gmi_model_closes_owned_client_but_not_external_clients(self) -> None:
        cfg = _make_config()
        model = create_gmi_model(MODEL_DEEPSEEK_V4_FLASH, config=cfg)
        assert isinstance(model, GMIChatCompletionsModel)
        underlying = model._client._client
        assert underlying.is_closed is False
        async with model:
            assert underlying.is_closed is False
        assert underlying.is_closed is True

        # External http_client must remain open after model.aclose()
        async with httpx.AsyncClient() as ext_http:
            ext_model = create_gmi_model(
                MODEL_DEEPSEEK_V4_FLASH, config=cfg, http_client=ext_http
            )
            await ext_model.aclose()
            assert ext_http.is_closed is False

        # External openai_client must remain open after model.aclose()
        ext_oa = create_gmi_client(config=cfg)
        try:
            ext_oa_model = create_gmi_model(
                MODEL_DEEPSEEK_V4_FLASH, config=cfg, openai_client=ext_oa
            )
            await ext_oa_model.aclose()
            assert ext_oa.is_closed() is False
        finally:
            await ext_oa.close()

    async def test_non_streaming_error_reads_stop_at_64kib(self) -> None:
        chunks = [b"A" * 32_768 for _ in range(10)]  # 320 KiB total across 10 chunks
        list_stream = _CountingChunkStream(chunks)
        router_stream = _CountingChunkStream(chunks)

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(500, stream=list_stream)
            return httpx.Response(500, stream=router_stream)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMICloudModelProvider(config=_make_config(), http_client=hc) as provider,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as router,
        ):
            with pytest.raises(GMIAPIError):
                await provider.list_models()
            with pytest.raises(GMIAPIError):
                await router.get_response(
                    None, "hi", ModelSettings(), [], None, [], ModelTracing.DISABLED
                )

        # 64 KiB cap = 2 chunks of 32 KiB (+ at most 1 chunk check), well below all 10 chunks.
        assert list_stream.chunks_read <= 3
        assert router_stream.chunks_read <= 3

    @pytest.mark.parametrize("bad_retry_after", ["inf", "-inf", "nan", "-5", "abc"])
    async def test_non_finite_or_negative_retry_after_ignored(
        self, bad_retry_after: str
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                headers={"Retry-After": bad_retry_after},
                json={"error": {"message": "rate limited"}},
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMICloudModelProvider(config=_make_config(), http_client=hc) as provider,
        ):
            with pytest.raises(GMIRateLimitError) as exc_info:
                await provider.list_models()
            assert exc_info.value.retry_after is None


class TestP2PolishAndConfigResolve:
    """P2-1 request_id redaction, P2-3 metadata merge/coalescing, CJ-2 config.resolve()."""

    async def test_router_redacts_secrets_in_request_id(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"X-Request-ID": f"req-{TEST_API_KEY}-{TEST_ORG_ID}"},
                json={"model": "m1", "message": {"role": "assistant", "content": "ok"}},
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=hc) as router,
        ):
            resp = await router.get_response(
                None, "hi", ModelSettings(), [], None, [], ModelTracing.DISABLED
            )
            assert resp.request_id is not None
            assert TEST_API_KEY not in resp.request_id
            assert TEST_ORG_ID not in resp.request_id
            assert "[REDACTED]" in resp.request_id

    async def test_multiple_routing_metadata_frames_merge_and_coalesce(self) -> None:
        sse = (
            b"event: routing_metadata\n"
            b'data: {"selected_model": "moonshotai/kimi-k3", "task_type": "coding", '
            b'"selected_mode": "quality", '
            b'"fallback_models": ["deepseek-ai/DeepSeek-V4-Pro"]}\n\n'
            b'data: {"routing_metadata": {"selected_model": "moonshotai/kimi-k3"}, '
            b'"choices": [{"delta": {"content": "Hi "}, "finish_reason": null}]}\n\n'
            b'data: {"routing_metadata": null, '
            b'"choices": [{"delta": {"content": "there"}, "finish_reason": "stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        seen_meta: list[GMIRoutingMetadata] = []

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_CountingChunkStream([sse]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc,
            GMIRouterModel(
                mode="quality",
                config=_make_config(),
                http_client=hc,
                on_routing_metadata=seen_meta.append,
            ) as router,
        ):
            async for _ in router.stream_response(
                None, "hi", ModelSettings(), [], None, [], ModelTracing.DISABLED
            ):
                pass

        assert len(seen_meta) == 1
        assert router.last_routing_metadata is not None
        assert router.last_routing_metadata.selected_model == "moonshotai/kimi-k3"
        assert router.last_routing_metadata.task_type == "coding"
        assert router.last_routing_metadata.fallback_models == ("deepseek-ai/DeepSeek-V4-Pro",)

    def test_config_resolve_merges_overrides_without_mutating_base(self) -> None:
        base = _make_config()
        same = GMICloudConfig.resolve(config=base)
        assert same is base

        overridden = GMICloudConfig.resolve(
            config=base,
            timeout=45.0,
            max_retries=4,
            organization_id="org_override_1",
        )
        assert overridden.api_key == base.api_key
        assert overridden.timeout == 45.0
        assert overridden.max_retries == 4
        assert overridden.organization_id == "org_override_1"
        assert base.organization_id == TEST_ORG_ID
