"""ModelProvider and OpenAI Chat Completions model adapter for GMI Cloud."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterable
from typing import Any, cast

import httpx
import openai

try:
    import httpx2 as _httpx2

    _HTTP_ERRORS: tuple[type[BaseException], ...] = (httpx.HTTPError, _httpx2.HTTPError)
except ImportError:
    _HTTP_ERRORS = (httpx.HTTPError,)

from agents.agent_output import AgentOutputSchemaBase
from agents.handoffs import Handoff
from agents.items import ModelResponse, TResponseInputItem, TResponseStreamEvent
from agents.model_settings import ModelSettings
from agents.models.interface import Model, ModelProvider, ModelTracing
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents.tool import Tool
from openai import AsyncOpenAI
from openai.types.responses.response_prompt_param import ResponsePromptParam

from ._config import GMICloudConfig, redact_credentials
from ._http import (
    _ManagedAsyncHTTPClient,
    map_openai_error,
    map_transport_error,
    request_json_bounded,
    validate_http_client,
)
from .exceptions import (
    GMICloudError,
    GMIInvalidResponseError,
    GMIStreamError,
    GMIValidationError,
)
from .router_model import GMIRouterModel, RoutingMetadataCallback
from .types import DEFAULT_MODEL, VALID_ROUTING_MODES, GMIModelInfo, RoutingMode

_PROVIDER_PREFIX = "gmicloud/"
_AUTOROUTE_PREFIX = "autoroute"


def _resolve_model_target(
    model_name: str | None, *, default_model: str
) -> tuple[str, RoutingMode | None]:
    """Normalize a requested model name and detect GMI Router autoroute targets."""
    raw = default_model if model_name is None else model_name
    if not isinstance(raw, str):
        raise GMIValidationError("model_name must be a string or None.")

    stripped = raw.strip()
    if not stripped:
        raise GMIValidationError("model_name must not be empty.")

    if stripped.startswith(_PROVIDER_PREFIX):
        stripped = stripped[len(_PROVIDER_PREFIX) :].strip()
        if not stripped:
            raise GMIValidationError("model_name must include a model ID after 'gmicloud/'.")

    if stripped == _AUTOROUTE_PREFIX:
        return ("autoroute:balanced", "balanced")

    if stripped.startswith(f"{_AUTOROUTE_PREFIX}:"):
        mode = stripped.split(":", 1)[1].strip()
        if mode not in VALID_ROUTING_MODES:
            valid = ", ".join(sorted(VALID_ROUTING_MODES))
            raise GMIValidationError(
                f"Invalid autoroute mode {mode!r} in model_name {model_name!r}. "
                f"Expected one of: {valid}."
            )
        return (f"autoroute:{mode}", cast(RoutingMode, mode))

    return (stripped, None)


class _ManagedOpenAIClient:
    """Pairs an owned AsyncOpenAI instance with a loop-aware _ManagedAsyncHTTPClient."""

    def __init__(
        self,
        *,
        config: GMICloudConfig,
        http_manager: _ManagedAsyncHTTPClient,
        openai_client: AsyncOpenAI | None = None,
    ) -> None:
        self._config = config
        self._http_manager = http_manager
        self._external_client: AsyncOpenAI | None = openai_client
        self._owned_client: AsyncOpenAI | None = None
        self._owned_http_client: httpx.AsyncClient | None = None

    def get_client(self) -> AsyncOpenAI:
        if self._external_client is not None:
            return self._external_client

        http_client = self._http_manager.get_client()
        if (
            self._owned_client is None
            or self._owned_http_client is not http_client
            or self._owned_client.is_closed()
        ):
            self._owned_client = create_gmi_client(
                config=self._config,
                http_client=http_client,
            )
            self._owned_http_client = http_client
        return self._owned_client

    def reset(self) -> None:
        self._owned_client = None
        self._owned_http_client = None


class GMIChatCompletionsModel(OpenAIChatCompletionsModel):
    """OpenAIChatCompletionsModel subclass that maps/scrubs errors and manages lifecycle."""

    def __init__(
        self,
        model: str,
        openai_client: AsyncOpenAI,
        *,
        secrets: Iterable[str | None] = (),
        _owns_client: bool = False,
        _client_factory: Callable[[], AsyncOpenAI] | None = None,
        _http_manager: _ManagedAsyncHTTPClient | None = None,
        _openai_manager: _ManagedOpenAIClient | None = None,
    ) -> None:
        super().__init__(model=model, openai_client=openai_client)
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)
        self._owns_client: bool = _owns_client
        self._client_factory: Callable[[], AsyncOpenAI] | None = _client_factory
        self._http_manager: _ManagedAsyncHTTPClient | None = _http_manager
        self._openai_manager: _ManagedOpenAIClient | None = _openai_manager

    def _refresh_client(self) -> AsyncOpenAI:
        if self._client_factory is not None:
            self._client = self._client_factory()
        return self._client

    def _get_client(self) -> AsyncOpenAI:
        self._refresh_client()
        return super()._get_client()

    async def close(self) -> None:
        """Close the underlying OpenAI/HTTP client if owned by this model."""
        if not self._owns_client:
            return
        if self._openai_manager is not None:
            self._openai_manager.reset()
        if self._http_manager is not None:
            await self._http_manager.aclose()
        elif not self._client.is_closed():
            await self._client.close()

    async def aclose(self) -> None:
        """Alias for ``close()``."""
        await self.close()

    async def __aenter__(self) -> GMIChatCompletionsModel:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> ModelResponse:
        self._refresh_client()
        try:
            return await super().get_response(
                system_instructions=system_instructions,
                input=input,
                model_settings=model_settings,
                tools=tools,
                output_schema=output_schema,
                handoffs=handoffs,
                tracing=tracing,
                previous_response_id=previous_response_id,
                conversation_id=conversation_id,
                prompt=prompt,
            )
        except GMICloudError:
            raise
        except json.JSONDecodeError:
            raise GMIInvalidResponseError(
                "GMI Cloud Inference Engine returned malformed JSON."
            ) from None
        except UnicodeDecodeError:
            raise GMIInvalidResponseError(
                "GMI Cloud Inference Engine returned invalid UTF-8 response bytes."
            ) from None
        except openai.APIError as exc:
            raise map_openai_error(exc, secrets=self._secrets) from None
        except _HTTP_ERRORS as exc:
            if isinstance(exc, Exception):
                raise map_transport_error(
                    exc, secrets=self._secrets, service="GMI Cloud Inference Engine"
                ) from None
            raise

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        self._refresh_client()
        try:
            async for event in super().stream_response(
                system_instructions=system_instructions,
                input=input,
                model_settings=model_settings,
                tools=tools,
                output_schema=output_schema,
                handoffs=handoffs,
                tracing=tracing,
                previous_response_id=previous_response_id,
                conversation_id=conversation_id,
                prompt=prompt,
            ):
                yield event
        except GMICloudError:
            raise
        except json.JSONDecodeError:
            raise GMIStreamError(
                "GMI Cloud Inference Engine stream emitted malformed JSON frame."
            ) from None
        except UnicodeDecodeError:
            raise GMIInvalidResponseError(
                "GMI Cloud Inference Engine stream emitted invalid UTF-8 bytes."
            ) from None
        except openai.APIError as exc:
            raise map_openai_error(exc, secrets=self._secrets, stream=True) from None
        except _HTTP_ERRORS as exc:
            safe_msg = redact_credentials(str(exc).strip(), secrets=self._secrets)
            exc_name = type(exc).__name__
            detail = f": {safe_msg}" if safe_msg else "."
            raise GMIStreamError(
                f"GMI Cloud Inference Engine stream error ({exc_name}){detail}"
            ) from None


def create_gmi_client(
    *,
    config: GMICloudConfig | None = None,
    api_key: str | None = None,
    organization_id: str | None = None,
    base_url: str | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    http_client: Any | None = None,
) -> AsyncOpenAI:
    """Create an ``AsyncOpenAI`` client configured for GMI Cloud Inference Engine.

    Disables HTTP redirects by default to prevent forwarding ``Authorization`` or
    ``X-Organization-ID`` headers across redirects. Caller-supplied ``http_client``
    instances must also have ``follow_redirects=False``.
    """
    resolved = GMICloudConfig.resolve(
        config=config,
        api_key=api_key,
        organization_id=organization_id,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )
    if http_client is not None:
        validate_http_client(http_client)
        effective_http_client: Any = http_client
    else:
        effective_http_client = httpx.AsyncClient(
            timeout=resolved.timeout,
            follow_redirects=False,
        )

    default_headers = resolved.build_default_headers()
    kwargs: dict[str, Any] = {
        "api_key": resolved.api_key,
        "base_url": resolved.base_url,
        "timeout": resolved.timeout,
        "max_retries": resolved.max_retries,
        "http_client": effective_http_client,
    }
    if default_headers:
        kwargs["default_headers"] = default_headers
    return AsyncOpenAI(**kwargs)


def create_gmi_model(
    model_name: str | None = None,
    *,
    config: GMICloudConfig | None = None,
    api_key: str | None = None,
    organization_id: str | None = None,
    base_url: str | None = None,
    router_base_url: str | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    openai_client: AsyncOpenAI | None = None,
    http_client: httpx.AsyncClient | None = None,
    on_routing_metadata: RoutingMetadataCallback | None = None,
) -> GMIChatCompletionsModel | GMIRouterModel:
    """Create a GMI Cloud OpenAI Agents SDK ``Model`` instance.

    Pass a GMI Inference Engine model ID (with or without a ``gmicloud/`` prefix)
    or ``autoroute``, ``autoroute:cost``, ``autoroute:balanced``, or
    ``autoroute:quality`` for GMI Router.

    Both returned model types support ``async with`` and ``await model.aclose()``
    to release any owned HTTP connection pool.
    """
    resolved = GMICloudConfig.resolve(
        config=config,
        api_key=api_key,
        organization_id=organization_id,
        base_url=base_url,
        router_base_url=router_base_url,
        timeout=timeout,
        max_retries=max_retries,
    )
    if http_client is not None:
        validate_http_client(http_client)

    target, route_mode = _resolve_model_target(model_name, default_model=DEFAULT_MODEL)
    if route_mode is not None:
        return GMIRouterModel(
            mode=route_mode,
            config=resolved,
            http_client=http_client,
            on_routing_metadata=on_routing_metadata,
        )

    if openai_client is not None:
        return GMIChatCompletionsModel(
            model=target,
            openai_client=openai_client,
            secrets=resolved.secrets,
            _owns_client=False,
        )

    http_manager = _ManagedAsyncHTTPClient(
        timeout=resolved.timeout,
        http_client=http_client,
    )
    openai_manager = _ManagedOpenAIClient(
        config=resolved,
        http_manager=http_manager,
    )
    return GMIChatCompletionsModel(
        model=target,
        openai_client=openai_manager.get_client(),
        secrets=resolved.secrets,
        _owns_client=http_manager.owns_client,
        _client_factory=openai_manager.get_client,
        _http_manager=http_manager,
        _openai_manager=openai_manager,
    )


class GMICloudModelProvider(ModelProvider):
    """OpenAI Agents SDK ``ModelProvider`` for GMI Cloud Inference Engine and GMI Router.

    Use directly with ``RunConfig(model_provider=GMICloudModelProvider())``.
    """

    def __init__(
        self,
        *,
        config: GMICloudConfig | None = None,
        api_key: str | None = None,
        organization_id: str | None = None,
        base_url: str | None = None,
        router_base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        default_model: str = DEFAULT_MODEL,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx.AsyncClient | None = None,
        on_routing_metadata: RoutingMetadataCallback | None = None,
    ) -> None:
        self._config = GMICloudConfig.resolve(
            config=config,
            api_key=api_key,
            organization_id=organization_id,
            base_url=base_url,
            router_base_url=router_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )
        # Validate default_model eagerly so invalid defaults fail fast.
        _resolve_model_target(default_model, default_model=DEFAULT_MODEL)
        self._default_model = default_model

        self._http_manager = _ManagedAsyncHTTPClient(
            timeout=self._config.timeout,
            http_client=http_client,
        )
        self._openai_manager = _ManagedOpenAIClient(
            config=self._config,
            http_manager=self._http_manager,
            openai_client=openai_client,
        )
        self._on_routing_metadata: RoutingMetadataCallback | None = on_routing_metadata

    @property
    def config(self) -> GMICloudConfig:
        """Return the validated GMI Cloud configuration."""
        return self._config

    @property
    def default_model(self) -> str:
        """Return the default model name used when ``get_model(None)`` is called."""
        return self._default_model

    def _get_openai_client(self) -> AsyncOpenAI:
        return self._openai_manager.get_client()

    def _get_http_client(self) -> httpx.AsyncClient:
        return self._http_manager.get_client()

    def get_model(self, model_name: str | None) -> Model:
        """Resolve a GMI Cloud model or GMI Router target into an Agents SDK ``Model``."""
        target, route_mode = _resolve_model_target(
            model_name, default_model=self._default_model
        )
        if route_mode is not None:
            return GMIRouterModel(
                mode=route_mode,
                config=self._config,
                on_routing_metadata=self._on_routing_metadata,
                _http_manager=self._http_manager,
                _owns_http_manager=False,
            )

        return GMIChatCompletionsModel(
            model=target,
            openai_client=self._get_openai_client(),
            secrets=self._config.secrets,
            _owns_client=False,
            _client_factory=self._get_openai_client,
        )

    async def list_models(self) -> list[GMIModelInfo]:
        """Fetch available models from GMI Cloud Inference Engine (`GET /models`)."""
        client = self._get_http_client()
        url = f"{self._config.base_url}/models"
        headers = self._config.build_headers(include_auth=True)
        headers["Accept"] = "application/json"

        parsed, _ = await request_json_bounded(
            client,
            "GET",
            url,
            headers=headers,
            timeout=self._config.timeout,
            secrets=self._config.secrets,
            service="GMI Cloud Inference Engine",
            context="GMI Cloud GET /models",
        )
        if not isinstance(parsed, dict):
            raise GMIInvalidResponseError(
                "GMI Cloud GET /models returned a non-object JSON payload."
            )

        data = parsed.get("data")
        if not isinstance(data, list):
            raise GMIInvalidResponseError(
                "GMI Cloud GET /models response is missing a 'data' list."
            )

        return [GMIModelInfo.from_dict(item) for item in data]

    async def aclose(self) -> None:
        """Close any HTTP or OpenAI clients owned by this provider."""
        self._openai_manager.reset()
        await self._http_manager.aclose()

    async def __aenter__(self) -> GMICloudModelProvider:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return (
            "GMICloudModelProvider("
            f"base_url={self._config.base_url!r}, "
            f"router_base_url={self._config.router_base_url!r}, "
            f"default_model={self._default_model!r})"
        )
