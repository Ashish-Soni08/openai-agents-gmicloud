"""ModelProvider and OpenAI Chat Completions model adapter for GMI Cloud."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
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
    decode_strict_json,
    map_http_status_error,
    map_openai_error,
    map_transport_error,
)
from .exceptions import (
    GMICloudError,
    GMIInvalidResponseError,
    GMIStreamError,
    GMITransportError,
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


def _resolve_config(
    *,
    config: GMICloudConfig | None = None,
    api_key: str | None = None,
    organization_id: str | None = None,
    base_url: str | None = None,
    router_base_url: str | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> GMICloudConfig:
    if config is None:
        return GMICloudConfig.from_env(
            api_key=api_key,
            organization_id=organization_id,
            base_url=base_url,
            router_base_url=router_base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    if any(
        v is not None
        for v in (api_key, organization_id, base_url, router_base_url, timeout, max_retries)
    ):
        return GMICloudConfig(
            api_key=api_key if api_key is not None else config.api_key,
            organization_id=(
                organization_id if organization_id is not None else config.organization_id
            ),
            base_url=base_url if base_url is not None else config.base_url,
            router_base_url=(
                router_base_url if router_base_url is not None else config.router_base_url
            ),
            timeout=timeout if timeout is not None else config.timeout,
            max_retries=max_retries if max_retries is not None else config.max_retries,
        )
    return config


class GMIChatCompletionsModel(OpenAIChatCompletionsModel):
    """OpenAIChatCompletionsModel subclass that maps and scrubs provider errors."""

    def __init__(
        self,
        model: str,
        openai_client: AsyncOpenAI,
        *,
        secrets: Iterable[str | None] = (),
    ) -> None:
        super().__init__(model=model, openai_client=openai_client)
        self._secrets: tuple[str, ...] = tuple(s for s in secrets if s)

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
        except openai.APIError as exc:
            raise map_openai_error(exc, secrets=self._secrets) from None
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
    """Create an ``AsyncOpenAI`` client configured for GMI Cloud Inference Engine."""
    resolved = _resolve_config(
        config=config,
        api_key=api_key,
        organization_id=organization_id,
        base_url=base_url,
        timeout=timeout,
        max_retries=max_retries,
    )
    default_headers = resolved.build_default_headers()
    kwargs: dict[str, Any] = {
        "api_key": resolved.api_key,
        "base_url": resolved.base_url,
        "timeout": resolved.timeout,
        "max_retries": resolved.max_retries,
    }
    if default_headers:
        kwargs["default_headers"] = default_headers
    if http_client is not None:
        kwargs["http_client"] = http_client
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
) -> Model:
    """Create a GMI Cloud OpenAI Agents SDK ``Model`` instance.

    Pass a GMI Inference Engine model ID (with or without a ``gmicloud/`` prefix)
    or ``autoroute``, ``autoroute:cost``, ``autoroute:balanced``, or
    ``autoroute:quality`` for GMI Router.
    """
    resolved = _resolve_config(
        config=config,
        api_key=api_key,
        organization_id=organization_id,
        base_url=base_url,
        router_base_url=router_base_url,
        timeout=timeout,
        max_retries=max_retries,
    )
    target, route_mode = _resolve_model_target(model_name, default_model=DEFAULT_MODEL)
    if route_mode is not None:
        return GMIRouterModel(
            mode=route_mode,
            config=resolved,
            http_client=http_client,
            on_routing_metadata=on_routing_metadata,
        )

    client = openai_client or create_gmi_client(config=resolved, http_client=http_client)
    return GMIChatCompletionsModel(model=target, openai_client=client, secrets=resolved.secrets)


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
        self._config = _resolve_config(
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

        self._openai_client: AsyncOpenAI | None = openai_client
        self._owns_openai_client: bool = openai_client is None
        self._http_client: httpx.AsyncClient | None = http_client
        self._owns_http_client: bool = http_client is None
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
        if self._openai_client is None:
            self._openai_client = create_gmi_client(
                config=self._config,
                http_client=self._http_client,
            )
            self._owns_openai_client = True
        return self._openai_client

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self._config.timeout,
                follow_redirects=False,
            )
            self._owns_http_client = True
        return self._http_client

    def get_model(self, model_name: str | None) -> Model:
        """Resolve a GMI Cloud model or GMI Router target into an Agents SDK ``Model``."""
        target, route_mode = _resolve_model_target(
            model_name, default_model=self._default_model
        )
        if route_mode is not None:
            return GMIRouterModel(
                mode=route_mode,
                config=self._config,
                http_client=self._get_http_client(),
                on_routing_metadata=self._on_routing_metadata,
            )

        return GMIChatCompletionsModel(
            model=target,
            openai_client=self._get_openai_client(),
            secrets=self._config.secrets,
        )

    async def list_models(self) -> list[GMIModelInfo]:
        """Fetch available models from GMI Cloud Inference Engine (`GET /models`)."""
        client = self._get_http_client()
        url = f"{self._config.base_url}/models"
        headers = self._config.build_headers(include_auth=True)
        headers["Accept"] = "application/json"

        try:
            response = await client.get(
                url,
                headers=headers,
                follow_redirects=False,
                timeout=self._config.timeout,
            )
        except httpx.HTTPError as exc:
            raise map_transport_error(
                exc, secrets=self._config.secrets, service="GMI Cloud Inference Engine"
            ) from None

        if 300 <= response.status_code < 400:
            raise GMITransportError(
                f"GMI Cloud Inference Engine refused redirect (HTTP {response.status_code})."
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            raise map_http_status_error(
                response.status_code,
                response.content,
                headers=dict(response.headers),
                secrets=self._config.secrets,
                service="GMI Cloud Inference Engine",
            ) from None

        parsed = decode_strict_json(response.content, context="GMI Cloud GET /models")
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
        if self._owns_openai_client and self._openai_client is not None:
            if self._owns_http_client or self._http_client is None:
                await self._openai_client.close()
            self._openai_client = None
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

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
