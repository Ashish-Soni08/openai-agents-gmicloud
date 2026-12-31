"""Tests for the guarded scripts/verify_live.py live verification CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import httpx
import pytest

from openai_agents_gmicloud import GMICloudConfig

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "verify_live.py"


def _load_verify_live() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_live_module", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


verify_live = _load_verify_live()


def _make_config() -> GMICloudConfig:
    return GMICloudConfig(
        api_key="gmi_verify_test_key_12345",
        base_url="https://api.gmi-serving.test/v1",
        router_base_url="https://console.gmicloud.test/api/v1/ie/recommendation",
        max_retries=0,
    )


class TestVerifyLiveGuards:
    def test_rejects_abbreviated_confirm_flag(self) -> None:
        parser = verify_live.build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["--c"])
        assert exc_info.value.code == 2

        with pytest.raises(SystemExit) as exc_info2:
            parser.parse_args(["--confirm"])
        assert exc_info2.value.code == 2

    def test_missing_confirm_live_exits_nonzero_without_network(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = verify_live.main([])
        captured = capsys.readouterr()
        assert code == 2
        assert "--confirm-live" in captured.err

    async def test_budget_tripwire_rejects_low_or_zero_max_calls(self) -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(500)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(verify_live.VerificationFailure, match="Budget tripwire"):
                await verify_live.run_live_verification(
                    max_calls=2,
                    config=_make_config(),
                    http_client=client,
                )
            with pytest.raises(verify_live.VerificationFailure, match="positive integer"):
                await verify_live.run_live_verification(
                    max_calls=0,
                    config=_make_config(),
                    http_client=client,
                )

        assert calls == 0


class TestVerifyLiveChecks:
    async def test_happy_path_all_four_checks_pass(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-ai/DeepSeek-V4-Flash-0731"}]},
                )
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "created": 1735600000,
                        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "OK"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            if request.url.path.endswith("/autoroute"):
                body = json.loads(request.content.decode("utf-8"))
                mode = body["mode"]
                return httpx.Response(
                    200,
                    json={
                        "model": "zai-org/GLM-5.3-Flash",
                        "message": {"role": "assistant", "content": f"Hello from {mode}"},
                        "routing_metadata": {
                            "selected_model": "zai-org/GLM-5.3-Flash",
                            "selected_mode": mode,
                            "recommendation_id": f"rec_{mode}",
                        },
                    },
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            summary = await verify_live.run_live_verification(
                config=_make_config(),
                http_client=client,
            )

        assert summary["catalog_count"] == "1"
        assert summary["inference_output"] == "OK"
        assert summary["router_cost_model"] == "zai-org/GLM-5.3-Flash"
        assert summary["router_balanced_model"] == "zai-org/GLM-5.3-Flash"

    async def test_fails_on_empty_inference_output(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-ai/DeepSeek-V4-Flash-0731"}]},
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-empty",
                    "object": "chat.completion",
                    "created": 1735600000,
                    "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "   "},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(verify_live.VerificationFailure, match="empty"):
                await verify_live.run_live_verification(
                    config=_make_config(),
                    http_client=client,
                )

    async def test_fails_on_mismatched_selected_mode(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/models"):
                return httpx.Response(
                    200,
                    json={"data": [{"id": "deepseek-ai/DeepSeek-V4-Flash-0731"}]},
                )
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(
                    200,
                    json={
                        "id": "cmpl-ok",
                        "object": "chat.completion",
                        "created": 1735600000,
                        "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "OK"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "model": "Qwen/Qwen3.8-Max",
                    "message": {"role": "assistant", "content": "Hello"},
                    "routing_metadata": {
                        "selected_model": "Qwen/Qwen3.8-Max",
                        "selected_mode": "quality",
                    },
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(verify_live.VerificationFailure, match="mismatched"):
                await verify_live.run_live_verification(
                    config=_make_config(),
                    http_client=client,
                )

    async def test_fails_on_empty_model_catalog(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"data": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(verify_live.VerificationFailure, match="empty model catalog"):
                await verify_live.run_live_verification(
                    config=_make_config(),
                    http_client=client,
                )
