"""Tests for GMICloudModelProvider, GMIChatCompletionsModel, and list_models()."""

from __future__ import annotations

import json
import traceback

import httpx
import pytest
from agents import Agent, RunConfig, Runner, function_tool

from openai_agents_gmicloud import (
    DEFAULT_MODEL,
    MODEL_DEEPSEEK_V4_FLASH,
    GMIAPIError,
    GMIAuthError,
    GMIChatCompletionsModel,
    GMICloudConfig,
    GMICloudModelProvider,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIRouterModel,
    GMITransportError,
    GMIValidationError,
    create_gmi_client,
    create_gmi_model,
)

TEST_API_KEY = "gmi_test_secret_key_987654321"
TEST_ORG_ID = "org_test_secret_555"


def _make_config() -> GMICloudConfig:
    return GMICloudConfig(
        api_key=TEST_API_KEY,
        organization_id=TEST_ORG_ID,
        base_url="https://api.gmi-serving.test/v1",
        router_base_url="https://console.gmicloud.test/api/v1/ie/recommendation",
        max_retries=0,
    )


class TestProviderModelResolution:
    async def test_get_model_resolves_inference_and_prefix(self) -> None:
        async with GMICloudModelProvider(config=_make_config()) as provider:
            m_default = provider.get_model(None)
            assert isinstance(m_default, GMIChatCompletionsModel)
            assert m_default.model == DEFAULT_MODEL

            m_direct = provider.get_model("moonshotai/kimi-k3")
            assert isinstance(m_direct, GMIChatCompletionsModel)
            assert m_direct.model == "moonshotai/kimi-k3"

            m_prefixed = provider.get_model("gmicloud/Qwen/Qwen3.8-Max")
            assert isinstance(m_prefixed, GMIChatCompletionsModel)
            assert m_prefixed.model == "Qwen/Qwen3.8-Max"

    @pytest.mark.parametrize(
        ("model_name", "expected_mode"),
        [
            ("autoroute", "balanced"),
            ("autoroute:cost", "cost"),
            ("autoroute:balanced", "balanced"),
            ("autoroute:quality", "quality"),
            ("gmicloud/autoroute", "balanced"),
            ("gmicloud/autoroute:quality", "quality"),
        ],
    )
    async def test_get_model_dispatches_autoroute_to_router_model(
        self, model_name: str, expected_mode: str
    ) -> None:
        async with GMICloudModelProvider(config=_make_config()) as provider:
            model = provider.get_model(model_name)
            assert isinstance(model, GMIRouterModel)
            assert model.mode == expected_mode

    @pytest.mark.parametrize("bad_name", ["", "   ", "gmicloud/", "autoroute:turbo"])
    async def test_get_model_rejects_invalid_names(self, bad_name: str) -> None:
        async with GMICloudModelProvider(config=_make_config()) as provider:
            with pytest.raises(GMIValidationError):
                provider.get_model(bad_name)

    async def test_convenience_factories(self) -> None:
        cfg = _make_config()
        client = create_gmi_client(config=cfg)
        try:
            assert str(client.base_url).rstrip("/") == cfg.base_url
        finally:
            await client.close()

        router_model = create_gmi_model("autoroute:cost", config=cfg)
        assert isinstance(router_model, GMIRouterModel)
        assert router_model.mode == "cost"
        await router_model.close()

        chat_model = create_gmi_model("gmicloud/deepseek-ai/DeepSeek-V4-Pro", config=cfg)
        assert isinstance(chat_model, GMIChatCompletionsModel)
        assert chat_model.model == "deepseek-ai/DeepSeek-V4-Pro"
        await chat_model.aclose()

    def test_provider_repr_does_not_leak_key(self) -> None:
        provider = GMICloudModelProvider(config=_make_config())
        assert TEST_API_KEY not in repr(provider)
        assert TEST_ORG_ID not in repr(provider)


class TestListModels:
    async def test_list_models_parses_valid_catalog(self) -> None:
        seen_headers: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen_headers.update(dict(request.headers))
            assert request.method == "GET"
            assert str(request.url) == "https://api.gmi-serving.test/v1/models"
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_DEEPSEEK_V4_FLASH,
                            "object": "model",
                            "owned_by": "deepseek-ai",
                            "created": 1735600000,
                        },
                        {"id": "moonshotai/kimi-k3", "object": "model"},
                    ],
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            models = await provider.list_models()

        assert len(models) == 2
        assert models[0].id == MODEL_DEEPSEEK_V4_FLASH
        assert models[0].owned_by == "deepseek-ai"
        assert models[0].created == 1735600000
        assert models[1].id == "moonshotai/kimi-k3"
        assert seen_headers["authorization"] == f"Bearer {TEST_API_KEY}"
        assert seen_headers["x-organization-id"] == TEST_ORG_ID

    @pytest.mark.parametrize(
        "raw_body",
        [
            b"",
            b"{}",
            b"not-json",
            b"\xff\xfe\xfd",
            b'{"data": "not-a-list"}',
            b'{"data": [{}]}',
            b'{"data": [{"id": "   "}]}',
            b"[]",
        ],
    )
    async def test_list_models_rejects_malformed_or_empty_200(self, raw_body: bytes) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=raw_body)

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            with pytest.raises(GMIInvalidResponseError):
                await provider.list_models()

    async def test_list_models_refuses_redirects(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"Location": "https://evil.example/models"})

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            with pytest.raises(GMITransportError, match="redirect"):
                await provider.list_models()

    async def test_list_models_maps_401_and_scrubs_secrets(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": (
                            f"Invalid Authorization: Bearer {TEST_API_KEY} for {TEST_ORG_ID}"
                        )
                    }
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            with pytest.raises(GMIAuthError) as exc_info:
                await provider.list_models()

        tb = traceback.format_exc()
        assert exc_info.value.status_code == 401
        assert exc_info.value.__cause__ is None
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered
            assert TEST_ORG_ID not in rendered

    async def test_list_models_maps_429_retry_after_and_caps_error_body(self) -> None:
        huge_body = (b"X" * 200_000) + TEST_API_KEY.encode("utf-8")

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                429,
                content=huge_body,
                headers={"Retry-After": "3.5", "X-Request-ID": "req_rate_1"},
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            with pytest.raises(GMIRateLimitError) as exc_info:
                await provider.list_models()

        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after == 3.5
        assert exc_info.value.request_id == "req_rate_1"
        assert len(str(exc_info.value)) < 1024
        assert TEST_API_KEY not in str(exc_info.value)

    async def test_list_models_maps_transport_error_without_secret_leak(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                f"Failed connecting with Authorization: Bearer {TEST_API_KEY}",
                request=request,
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            with pytest.raises(GMITransportError) as exc_info:
                await provider.list_models()

        tb = traceback.format_exc()
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered


class TestRunnerWithInferenceEngine:
    async def test_runner_run_basic_chat_completion(self) -> None:
        captured: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("authorization")
            captured["org"] = request.headers.get("x-organization-id")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-123",
                    "object": "chat.completion",
                    "created": 1735600000,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "GMI Cloud says hello.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 5,
                        "total_tokens": 17,
                    },
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            agent = Agent(
                name="Test Agent",
                instructions="Be concise.",
                model=f"gmicloud/{MODEL_DEEPSEEK_V4_FLASH}",
            )
            result = await Runner.run(
                agent,
                "Say hello.",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )

        assert result.final_output == "GMI Cloud says hello."
        assert captured["url"] == "https://api.gmi-serving.test/v1/chat/completions"
        assert captured["auth"] == f"Bearer {TEST_API_KEY}"
        assert captured["org"] == TEST_ORG_ID
        body = captured["body"]
        assert isinstance(body, dict)
        assert body["model"] == MODEL_DEEPSEEK_V4_FLASH

    async def test_runner_run_tool_calling_round_trip(self) -> None:
        call_count = 0

        @function_tool
        def add_numbers(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-tool-1",
                        "object": "chat.completion",
                        "created": 1735600001,
                        "model": MODEL_DEEPSEEK_V4_FLASH,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_add_1",
                                            "type": "function",
                                            "function": {
                                                "name": "add_numbers",
                                                "arguments": '{"a": 19, "b": 23}',
                                            },
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 10,
                            "total_tokens": 30,
                        },
                    },
                )
            body = json.loads(request.content.decode("utf-8"))
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            assert tool_msgs and tool_msgs[0]["content"] == "42"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-tool-2",
                    "object": "chat.completion",
                    "created": 1735600002,
                    "model": MODEL_DEEPSEEK_V4_FLASH,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "The sum is 42.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 35,
                        "completion_tokens": 6,
                        "total_tokens": 41,
                    },
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            agent = Agent(
                name="Calculator",
                instructions="Use add_numbers for addition.",
                model=MODEL_DEEPSEEK_V4_FLASH,
                tools=[add_numbers],
            )
            result = await Runner.run(
                agent,
                "What is 19 + 23?",
                run_config=RunConfig(model_provider=provider, tracing_disabled=True),
            )

        assert call_count == 2
        assert result.final_output == "The sum is 42."

    async def test_chat_model_error_mapping_scrubs_secrets_and_detaches_traceback(
        self,
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                500,
                json={
                    "error": {
                        "message": (
                            f"Backend failed with Bearer {TEST_API_KEY} org={TEST_ORG_ID}"
                        )
                    }
                },
            )

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client,
            GMICloudModelProvider(config=_make_config(), http_client=http_client) as provider,
        ):
            agent = Agent(name="Error Agent", model=MODEL_DEEPSEEK_V4_FLASH)
            with pytest.raises(GMIAPIError) as exc_info:
                await Runner.run(
                    agent,
                    "Trigger error",
                    run_config=RunConfig(model_provider=provider, tracing_disabled=True),
                )

        tb = traceback.format_exc()
        assert exc_info.value.status_code == 500
        assert exc_info.value.__cause__ is None
        assert exc_info.value.__suppress_context__ is True
        for rendered in (str(exc_info.value), repr(exc_info.value), tb):
            assert TEST_API_KEY not in rendered
            assert TEST_ORG_ID not in rendered
