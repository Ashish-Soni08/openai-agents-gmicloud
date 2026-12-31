"""Tests for GMIRouterModel non-streaming, streaming SSE, validation, and security."""

from __future__ import annotations

import json
import traceback
from collections.abc import AsyncIterator

import httpx
import pytest
from agents import Agent, RunConfig, Runner, function_tool
from agents.model_settings import ModelSettings
from agents.models.interface import ModelTracing
from openai.types.responses import ResponseCompletedEvent, ResponseTextDeltaEvent
from pydantic import BaseModel

from openai_agents_gmicloud import (
    GMIAuthError,
    GMICloudConfig,
    GMICloudModelProvider,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIRouterModel,
    GMIRoutingMetadata,
    GMIStreamError,
    GMITransportError,
    GMIValidationError,
)

TEST_API_KEY = "gmi_router_secret_key_123456"
TEST_ORG_ID = "org_router_secret_777"
ROUTER_ENDPOINT = "https://console.gmicloud.test/api/v1/ie/recommendation/autoroute"


def _make_config() -> GMICloudConfig:
    return GMICloudConfig(
        api_key=TEST_API_KEY,
        organization_id=TEST_ORG_ID,
        base_url="https://api.gmi-serving.test/v1",
        router_base_url="https://console.gmicloud.test/api/v1/ie/recommendation",
        max_retries=0,
    )


class _ChunkedAsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, fail_after: int | None = None) -> None:
        self._chunks = chunks
        self._fail_after = fail_after

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            yield chunk
            if self._fail_after is not None and idx == self._fail_after:
                raise httpx.ReadError(
                    f"Connection reset with Authorization: Bearer {TEST_API_KEY}"
                )

    async def aclose(self) -> None:
        return None


class TestRouterValidation:
    def test_invalid_mode_rejected(self) -> None:
        with pytest.raises(GMIValidationError, match="Invalid GMI Router mode"):
            GMIRouterModel(mode="fastest", config=_make_config())  # type: ignore[arg-type]

    async def test_rejects_tools_on_router_model(self) -> None:
        @function_tool
        def ping() -> str:
            """Return pong."""
            return "pong"

        async with GMIRouterModel(mode="balanced", config=_make_config()) as model:
            agent = Agent(name="Router Tools", model=model, tools=[ping])
            with pytest.raises(GMIValidationError, match="tool calling"):
                await Runner.run(
                    agent,
                    "Call ping",
                    run_config=RunConfig(tracing_disabled=True),
                )

    async def test_rejects_handoffs_on_router_model(self) -> None:
        async with GMIRouterModel(mode="balanced", config=_make_config()) as model:
            sub_agent = Agent(name="Specialist", model=model)
            parent = Agent(name="Triage", model=model, handoffs=[sub_agent])
            with pytest.raises(GMIValidationError, match="handoffs"):
                await Runner.run(
                    parent,
                    "Route this",
                    run_config=RunConfig(tracing_disabled=True),
                )

    async def test_rejects_output_schema_on_router_model(self) -> None:
        class Answer(BaseModel):
            summary: str

        async with GMIRouterModel(mode="balanced", config=_make_config()) as model:
            agent = Agent(name="Structured", model=model, output_type=Answer)
            with pytest.raises(GMIValidationError, match="structured output"):
                await Runner.run(
                    agent,
                    "Give summary",
                    run_config=RunConfig(tracing_disabled=True),
                )

    async def test_rejects_responses_only_server_state(self) -> None:
        async with GMIRouterModel(mode="cost", config=_make_config()) as model:
            with pytest.raises(GMIValidationError, match="Responses-only"):
                await model.get_response(
                    system_instructions=None,
                    input="Hi",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                    previous_response_id="resp_123",
                    conversation_id=None,
                    prompt=None,
                )

    async def test_rejects_non_text_input_items(self) -> None:
        async with GMIRouterModel(mode="cost", config=_make_config()) as model:
            with pytest.raises(GMIValidationError, match="does not support input item type"):
                await model.get_response(
                    system_instructions=None,
                    input=[{"type": "function_call_output", "call_id": "c1", "output": "ok"}],  # type: ignore[list-item]
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )

            with pytest.raises(GMIValidationError, match="text content only"):
                await model.get_response(
                    system_instructions=None,
                    input=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": "https://img.test/a.png"}
                            ],
                        }
                    ],  # type: ignore[list-item]
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )


class TestRouterNonStreaming:
    async def test_runner_run_non_streaming_and_callbacks(self) -> None:
        captured: dict[str, object] = {}
        seen_meta: list[GMIRoutingMetadata] = []

        async def async_callback(meta: GMIRoutingMetadata) -> None:
            seen_meta.append(meta)

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["org"] = request.headers.get("x-organization-id")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                headers={"X-Recommendation-ID": "rec_header_fallback"},
                json={
                    "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                    "message": {
                        "role": "assistant",
                        "content": "Routed response text.",
                    },
                    "routing_metadata": {
                        "selected_model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                        "task_type": "general_qa",
                        "selected_mode": "balanced",
                        "fallback_models": ["zai-org/GLM-5.3-Flash"],
                        "recommendation_id": "rec_body_001",
                    },
                    "usage": {
                        "prompt_tokens": 14,
                        "completion_tokens": 4,
                        "total_tokens": 18,
                    },
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="balanced",
                config=_make_config(),
                http_client=http_client,
                on_routing_metadata=async_callback,
            ) as model,
        ):
            agent = Agent(
                name="Router Agent",
                instructions="Keep it short.",
                model=model,
            )
            result = await Runner.run(
                agent,
                "Hello router",
                run_config=RunConfig(tracing_disabled=True),
            )

        assert result.final_output == "Routed response text."
        assert captured["url"] == ROUTER_ENDPOINT
        assert captured["auth"] == f"Bearer {TEST_API_KEY}"
        assert captured["org"] == TEST_ORG_ID
        assert captured["body"] == {
            "messages": [
                {"role": "system", "content": "Keep it short."},
                {"role": "user", "content": "Hello router"},
            ],
            "mode": "balanced",
            "stream": False,
        }
        assert len(seen_meta) == 1
        assert model.last_routing_metadata == seen_meta[0]
        assert seen_meta[0].selected_model == "deepseek-ai/DeepSeek-V4-Flash-0731"
        assert seen_meta[0].task_type == "general_qa"
        assert seen_meta[0].selected_mode == "balanced"
        assert seen_meta[0].fallback_models == ("zai-org/GLM-5.3-Flash",)
        assert seen_meta[0].recommendation_id == "rec_body_001"

    async def test_header_recommendation_id_fallback_and_multiturn_messages(self) -> None:
        seen_body: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen_body.update(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"X-Recommendation-ID": "rec_from_header_77"},
                json={
                    "model": "zai-org/GLM-5.3-Flash",
                    "message": {"role": "assistant", "content": "Follow-up reply."},
                    "routing_metadata": {
                        "selected_model": "zai-org/GLM-5.3-Flash",
                        "selected_mode": "cost",
                    },
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="cost", config=_make_config(), http_client=http_client
            ) as model,
        ):
            multiturn_items: list[object] = [
                {"role": "developer", "content": "Dev note"},
                {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
                {"role": "user", "content": "Follow up"},
            ]
            resp = await model.get_response(
                system_instructions="System prompt",
                input=multiturn_items,  # type: ignore[arg-type]
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            )

        assert seen_body["messages"] == [
            {"role": "system", "content": "System prompt"},
            {"role": "system", "content": "Dev note"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Follow up"},
        ]
        assert model.last_routing_metadata is not None
        assert model.last_routing_metadata.recommendation_id == "rec_from_header_77"
        assert resp.request_id == "rec_from_header_77"

    @pytest.mark.parametrize(
        "raw_body",
        [
            b"",
            b"{}",
            b"not-json",
            b"\x80\x81\x82",
            b'{"model": "deepseek-ai/DeepSeek-V4-Flash-0731"}',
            b'{"message": {"role": "assistant", "content": "missing model"}}',
            b'{"model": "   ", "message": {"role": "assistant", "content": "blank model"}}',
        ],
    )
    async def test_non_streaming_rejects_malformed_or_incomplete_200(
        self, raw_body: bytes
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=raw_body)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="balanced", config=_make_config(), http_client=http_client
            ) as model,
        ):
            with pytest.raises(GMIInvalidResponseError):
                await model.get_response(
                    system_instructions=None,
                    input="Hello",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )

    async def test_non_streaming_refuses_redirects_and_scrubs_auth_errors(self) -> None:
        def redirect_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(307, headers={"Location": "https://other.example/autoroute"})

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(redirect_handler)) as client,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=client) as model,
        ):
            with pytest.raises(GMITransportError, match="redirect"):
                await model.get_response(
                    system_instructions=None,
                    input="Hello",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )

        def auth_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={"detail": f"Unauthorized Bearer {TEST_API_KEY} ({TEST_ORG_ID})"},
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(auth_handler)) as client,
            GMIRouterModel(mode="cost", config=_make_config(), http_client=client) as model,
        ):
            with pytest.raises(GMIAuthError) as exc_info:
                await model.get_response(
                    system_instructions=None,
                    input="Hello",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                )

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered
            assert TEST_ORG_ID not in rendered


class TestRouterStreaming:
    async def test_runner_run_streamed_end_to_end_sse_and_metadata(self) -> None:
        # Split a multi-byte UTF-8 sequence across two chunks to verify incremental decoding.
        sse_full = (
            "event: routing_metadata\n"
            'data: {"selected_model": "moonshotai/kimi-k3", "task_type": "coding", '
            '"selected_mode": "quality", '
            '"fallback_models": ["deepseek-ai/DeepSeek-V4-Pro"]}\n\n'
            'data: {"model": "moonshotai/kimi-k3", "choices": [{"index": 0, '
            '"delta": {"content": "Hello "}, "finish_reason": null}]}\n\n'
            'data: {"model": "moonshotai/kimi-k3", "choices": [{"index": 0, '
            '"delta": {"content": "world \u2713"}, "finish_reason": null}]}\n\n'
            'data: {"model": "moonshotai/kimi-k3", "choices": [{"index": 0, '
            '"delta": {}, "finish_reason": "stop"}], '
            '"usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        split_at = sse_full.index(b"\xe2\x9c\x93") + 1
        chunks = [sse_full[:split_at], sse_full[split_at:]]
        recorded_meta: list[GMIRoutingMetadata] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            assert body["stream"] is True
            assert body["mode"] == "quality"
            return httpx.Response(
                200,
                headers={
                    "Content-Type": "text/event-stream",
                    "X-Recommendation-ID": "rec_stream_hdr_99",
                },
                stream=_ChunkedAsyncStream(chunks),
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(
                config=_make_config(),
                http_client=http_client,
                on_routing_metadata=recorded_meta.append,
            ) as provider,
        ):
            agent = Agent(
                name="Streaming Agent",
                instructions="Stream cleanly.",
                model="autoroute:quality",
            )
            streamed = Runner.run_streamed(
                agent,
                "Stream a greeting",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )
            deltas: list[str] = []
            saw_completed = False
            async for event in streamed.stream_events():
                if event.type == "raw_response_event":
                    if isinstance(event.data, ResponseTextDeltaEvent):
                        deltas.append(event.data.delta)
                    elif isinstance(event.data, ResponseCompletedEvent):
                        saw_completed = True

        assert deltas == ["Hello ", "world \u2713"]
        assert saw_completed is True
        assert streamed.final_output == "Hello world \u2713"
        assert len(recorded_meta) == 1
        assert recorded_meta[0].selected_model == "moonshotai/kimi-k3"
        assert recorded_meta[0].task_type == "coding"
        assert recorded_meta[0].selected_mode == "quality"
        assert recorded_meta[0].fallback_models == ("deepseek-ai/DeepSeek-V4-Pro",)
        assert recorded_meta[0].recommendation_id == "rec_stream_hdr_99"

    async def test_streaming_embedded_routing_metadata_frame(self) -> None:
        sse = (
            b'data: {"routing_metadata": {"selected_model": "zai-org/GLM-5.3-Flash", '
            b'"selected_mode": "cost", "recommendation_id": "rec_embedded_1"}}\n\n'
            b'data: {"choices": [{"delta": {"content": "Fast reply"}, '
            b'"finish_reason": "stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_ChunkedAsyncStream([sse]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="cost", config=_make_config(), http_client=http_client
            ) as model,
        ):
            agent = Agent(name="Cost Stream", model=model)
            streamed = Runner.run_streamed(
                agent, "Say hi", run_config=RunConfig(tracing_disabled=True)
            )
            async for _ in streamed.stream_events():
                pass

        assert streamed.final_output == "Fast reply"
        assert model.last_routing_metadata is not None
        assert model.last_routing_metadata.selected_model == "zai-org/GLM-5.3-Flash"
        assert model.last_routing_metadata.recommendation_id == "rec_embedded_1"

    async def test_streaming_mid_stream_error_frame_scrubs_secrets(self) -> None:
        sse = (
            'data: {"choices": [{"delta": {"content": "Partial "}, "finish_reason": null}]}\n\n'
            f'data: {{"error": {{"message": "Upstream error with Bearer {TEST_API_KEY}"}}}}\n\n'
        ).encode()

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_ChunkedAsyncStream([sse]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="balanced", config=_make_config(), http_client=http_client
            ) as model,
        ):
            agent = Agent(name="Error Stream", model=model)
            streamed = Runner.run_streamed(
                agent, "Trigger error", run_config=RunConfig(tracing_disabled=True)
            )
            with pytest.raises(GMIStreamError) as exc_info:
                async for _ in streamed.stream_events():
                    pass

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered

    async def test_streaming_mid_stream_transport_error_scrubs_secrets(self) -> None:
        chunks = [
            b'data: {"choices": [{"delta": {"content": "Hi"}, "finish_reason": null}]}\n\n',
            b"data: [DONE]\n\n",
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_ChunkedAsyncStream(chunks, fail_after=0))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="balanced", config=_make_config(), http_client=http_client
            ) as model,
        ):
            with pytest.raises(GMIStreamError) as exc_info:
                async for _ in model.stream_response(
                    system_instructions=None,
                    input="Hi",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                ):
                    pass

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered

    @pytest.mark.parametrize(
        ("sse_bytes", "expected_exc"),
        [
            (b"data: {not-valid-json}\n\n", GMIStreamError),
            (b'data: {"choices": [{"delta": {"content": "half"}}]}\n\n', GMIStreamError),
            (b"data: \xff\xfe\xfd\n\n", GMIInvalidResponseError),
            (b"data: [DONE]\n\n", GMIInvalidResponseError),
        ],
    )
    async def test_streaming_malformed_or_truncated_streams(
        self, sse_bytes: bytes, expected_exc: type[Exception]
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_ChunkedAsyncStream([sse_bytes]))

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="cost", config=_make_config(), http_client=http_client
            ) as model,
        ):
            with pytest.raises(expected_exc):
                async for _ in model.stream_response(
                    system_instructions=None,
                    input="Hi",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                ):
                    pass

    async def test_streaming_http_429_reads_bounded_body(self) -> None:
        chunks = [b"E" * 32_768, b"F" * 32_768, b"G" * 32_768, TEST_API_KEY.encode("utf-8")]

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                headers={"Retry-After": "12"},
                stream=_ChunkedAsyncStream(chunks),
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMIRouterModel(
                mode="cost", config=_make_config(), http_client=http_client
            ) as model,
        ):
            with pytest.raises(GMIRateLimitError) as exc_info:
                async for _ in model.stream_response(
                    system_instructions=None,
                    input="Hi",
                    model_settings=ModelSettings(),
                    tools=[],
                    output_schema=None,
                    handoffs=[],
                    tracing=ModelTracing.DISABLED,
                ):
                    pass

        assert exc_info.value.retry_after == 12.0
        assert TEST_API_KEY not in str(exc_info.value)
