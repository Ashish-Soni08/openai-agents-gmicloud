"""OpenAI Agents SDK Model implementation backed by GMI Router (/autoroute)."""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from typing import Any, cast

import httpx
from agents.agent_output import AgentOutputSchemaBase
from agents.handoffs import Handoff
from agents.items import ModelResponse, TResponseInputItem, TResponseStreamEvent
from agents.model_settings import ModelSettings
from agents.models.fake_id import FAKE_RESPONSES_ID
from agents.models.interface import Model, ModelTracing
from agents.tool import Tool
from openai.types.responses import ResponseOutputMessage, ResponseOutputText
from openai.types.responses.response_prompt_param import ResponsePromptParam

from ._config import GMICloudConfig, redact_credentials, validate_header_value
from ._http import (
    _ManagedAsyncHTTPClient,
    iter_sse_events_from_bytes,
    map_http_status_error,
    map_transport_error,
    read_bounded_error_body,
    request_json_bounded,
)
from ._router_stream import _RouterStreamState, build_agents_usage
from .exceptions import (
    GMICloudError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIStreamError,
    GMIValidationError,
)
from .types import VALID_ROUTING_MODES, GMIRoutingMetadata, RoutingMode

RoutingMetadataCallback = Callable[[GMIRoutingMetadata], Awaitable[None] | None]

_SUPPORTED_MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant"})
_SUPPORTED_ROUTER_MODEL_SETTINGS = frozenset(
    {"extra_body", "extra_headers", "timeout", "retry", "preserve_raw_usage"}
)
_RESERVED_EXTRA_HEADERS = frozenset({"authorization", "x-organization-id"})


def _validate_mode(mode: str) -> RoutingMode:
    if not isinstance(mode, str) or mode not in VALID_ROUTING_MODES:
        valid = ", ".join(sorted(VALID_ROUTING_MODES))
        raise GMIValidationError(f"Invalid GMI Router mode {mode!r}. Expected one of: {valid}.")
    return cast(RoutingMode, mode)


def _extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            part_map: Mapping[str, Any] | None = None
            if isinstance(part, Mapping):
                part_map = part
            elif hasattr(part, "model_dump"):
                dumped = part.model_dump()
                if isinstance(dumped, Mapping):
                    part_map = dumped

            if part_map is None:
                raise GMIValidationError(
                    "GMI Router (/autoroute) received an unsupported message content part."
                )

            part_type = part_map.get("type")
            if part_type in ("input_text", "output_text", "text"):
                text = part_map.get("text")
                if isinstance(text, str):
                    parts.append(text)
                    continue
                raise GMIValidationError(
                    "GMI Router (/autoroute) text content part is missing a string 'text'."
                )
            raise GMIValidationError(
                "GMI Router (/autoroute) supports text content only; "
                f"got part type {part_type!r}."
            )
        return "".join(parts)

    raise GMIValidationError(
        "GMI Router (/autoroute) message content must be a string or list of text parts."
    )


def _build_messages(
    system_instructions: str | None,
    input_data: str | list[TResponseInputItem],
) -> list[dict[str, str]]:
    """Convert OpenAI Agents SDK system instructions and input items to chat messages."""
    messages: list[dict[str, str]] = []
    if system_instructions is not None and system_instructions != "":
        messages.append({"role": "system", "content": system_instructions})

    if isinstance(input_data, str):
        messages.append({"role": "user", "content": input_data})
        return messages

    for raw_item in input_data:
        item: Mapping[str, Any]
        if isinstance(raw_item, Mapping):
            item = raw_item
        elif hasattr(raw_item, "model_dump"):
            dumped = raw_item.model_dump()
            if not isinstance(dumped, Mapping):
                raise GMIValidationError(
                    "GMI Router (/autoroute) received an unreadable input item."
                )
            item = dumped
        else:
            raise GMIValidationError(
                "GMI Router (/autoroute) received an unsupported input item."
            )

        item_type = item.get("type")
        if item_type is not None and item_type != "message":
            raise GMIValidationError(
                f"GMI Router (/autoroute) does not support input item type {item_type!r}; "
                "use a GMI Inference Engine model via GMICloudModelProvider."
            )

        role = item.get("role")
        if not isinstance(role, str) or role not in _SUPPORTED_MESSAGE_ROLES:
            raise GMIValidationError(
                f"GMI Router (/autoroute) received unsupported message role {role!r}."
            )

        normalized_role = "system" if role == "developer" else role
        text_content = _extract_text_content(item.get("content", ""))
        messages.append({"role": normalized_role, "content": text_content})

    if not messages:
        raise GMIValidationError("GMI Router (/autoroute) requires at least one message.")

    return messages


def _resolve_router_model_settings(
    model_settings: ModelSettings,
    *,
    default_timeout: float,
) -> tuple[float, dict[str, str], dict[str, Any]]:
    """Validate ModelSettings for /autoroute and return (timeout, extra_headers, extra_body)."""
    unsupported = sorted(
        f.name
        for f in dataclasses.fields(model_settings)
        if f.name not in _SUPPORTED_ROUTER_MODEL_SETTINGS
        and getattr(model_settings, f.name) is not None
    )
    if unsupported:
        joined = ", ".join(unsupported)
        raise GMIValidationError(
            f"GMI Router (/autoroute) does not support ModelSettings field(s): {joined}. "
            "Pass custom router fields via ModelSettings(extra_body=...) or use a "
            "GMI Inference Engine model via GMICloudModelProvider."
        )

    effective_timeout = default_timeout
    raw_timeout = model_settings.timeout
    if raw_timeout is not None:
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(raw_timeout)
            or raw_timeout <= 0
        ):
            raise GMIValidationError("ModelSettings.timeout must be a finite positive number.")
        effective_timeout = float(raw_timeout)

    extra_headers: dict[str, str] = {}
    raw_headers = model_settings.extra_headers
    if raw_headers is not None:
        if not isinstance(raw_headers, Mapping):
            raise GMIValidationError("ModelSettings.extra_headers must be a mapping.")
        for raw_key, raw_val in raw_headers.items():
            if not isinstance(raw_key, str) or not isinstance(raw_val, str):
                raise GMIValidationError(
                    "ModelSettings.extra_headers keys and values must be strings."
                )
            try:
                key = validate_header_value(raw_key, field_name="extra_headers key")
                val = validate_header_value(raw_val, field_name=f"extra_headers[{key!r}]")
            except GMIConfigError as exc:
                raise GMIValidationError(str(exc)) from None
            if key.lower() in _RESERVED_EXTRA_HEADERS:
                raise GMIValidationError(
                    f"ModelSettings.extra_headers cannot override reserved header {key!r}."
                )
            extra_headers[key] = val

    extra_body: dict[str, Any] = {}
    raw_extra_body = model_settings.extra_body
    if raw_extra_body is not None:
        if not isinstance(raw_extra_body, Mapping):
            raise GMIValidationError("ModelSettings.extra_body must be a mapping.")
        for key, val in raw_extra_body.items():
            if key not in ("messages", "mode", "stream"):
                extra_body[key] = val

    return effective_timeout, extra_headers, extra_body


def _extract_non_streaming_content_and_model(
    data: Any,
) -> tuple[str, str, Mapping[str, Any] | None]:
    """Validate and extract assistant text, selected model, and routing metadata."""
    if not isinstance(data, Mapping) or not data:
        raise GMIInvalidResponseError(
            "GMI Router (/autoroute) returned an empty or non-object JSON response."
        )

    routing_raw = data.get("routing_metadata")
    routing_map: Mapping[str, Any] | None = (
        routing_raw if isinstance(routing_raw, Mapping) else None
    )

    content: str | None = None
    message_obj = data.get("message")
    if isinstance(message_obj, Mapping):
        msg_content = message_obj.get("content")
        if isinstance(msg_content, str):
            content = msg_content
    elif isinstance(data.get("choices"), list) and data["choices"]:
        first_choice = data["choices"][0]
        if isinstance(first_choice, Mapping):
            choice_msg = first_choice.get("message")
            if isinstance(choice_msg, Mapping) and isinstance(choice_msg.get("content"), str):
                content = choice_msg["content"]

    if content is None:
        raise GMIInvalidResponseError(
            "GMI Router (/autoroute) response is missing assistant message content."
        )

    top_model = data.get("model")
    selected_from_meta = routing_map.get("selected_model") if routing_map is not None else None
    model_id: str | None = None
    for candidate in (selected_from_meta, top_model):
        if isinstance(candidate, str) and candidate.strip():
            model_id = candidate.strip()
            break

    if model_id is None:
        raise GMIInvalidResponseError(
            "GMI Router (/autoroute) response is missing a model identifier."
        )

    return content, model_id, routing_map


class GMIRouterModel(Model):
    """OpenAI Agents SDK Model backed by GMI Router (`POST /autoroute`).

    Supports ``cost``, ``balanced``, and ``quality`` routing modes for both
    non-streaming (``Runner.run``) and SSE streaming (``Runner.run_streamed``).
    Records the latest routing decision in ``last_routing_metadata`` and
    optionally invokes ``on_routing_metadata``.
    """

    def __init__(
        self,
        *,
        mode: RoutingMode = "balanced",
        config: GMICloudConfig | None = None,
        api_key: str | None = None,
        organization_id: str | None = None,
        router_base_url: str | None = None,
        timeout: float | None = None,
        http_client: httpx.AsyncClient | None = None,
        on_routing_metadata: RoutingMetadataCallback | None = None,
        _http_manager: _ManagedAsyncHTTPClient | None = None,
        _owns_http_manager: bool = True,
    ) -> None:
        self._mode: RoutingMode = _validate_mode(mode)
        self._config = GMICloudConfig.resolve(
            config=config,
            api_key=api_key,
            organization_id=organization_id,
            router_base_url=router_base_url,
            timeout=timeout,
        )

        self.model: str = f"autoroute:{self._mode}"
        if _http_manager is not None:
            self._http_manager = _http_manager
            self._owns_http_manager = _owns_http_manager
        else:
            self._http_manager = _ManagedAsyncHTTPClient(
                timeout=self._config.timeout,
                http_client=http_client,
            )
            self._owns_http_manager = self._http_manager.owns_client

        self._on_routing_metadata: RoutingMetadataCallback | None = on_routing_metadata
        self.last_routing_metadata: GMIRoutingMetadata | None = None

    @property
    def mode(self) -> RoutingMode:
        """Return the configured GMI Router optimization mode."""
        return self._mode

    @property
    def config(self) -> GMICloudConfig:
        """Return the validated GMI Cloud configuration."""
        return self._config

    @property
    def endpoint_url(self) -> str:
        """Return the full GMI Router /autoroute endpoint URL."""
        return f"{self._config.router_base_url}/autoroute"

    def _get_client(self) -> httpx.AsyncClient:
        return self._http_manager.get_client()

    async def close(self) -> None:
        """Close the underlying HTTP client if owned by this model."""
        if self._owns_http_manager:
            await self._http_manager.aclose()

    async def aclose(self) -> None:
        """Alias for ``close()``."""
        await self.close()

    async def __aenter__(self) -> GMIRouterModel:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def __repr__(self) -> str:
        return (
            f"GMIRouterModel(mode={self._mode!r}, "
            f"router_base_url={self._config.router_base_url!r})"
        )

    def _validate_request_features(
        self,
        *,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> None:
        if tools:
            raise GMIValidationError(
                "GMI Router (/autoroute) does not support tool calling; "
                "use a GMI Inference Engine model via GMICloudModelProvider for tools."
            )
        if handoffs:
            raise GMIValidationError(
                "GMI Router (/autoroute) does not support handoffs; "
                "use a GMI Inference Engine model via GMICloudModelProvider for handoffs."
            )
        if output_schema is not None:
            raise GMIValidationError(
                "GMI Router (/autoroute) does not support structured output schemas; "
                "use a GMI Inference Engine model via GMICloudModelProvider."
            )
        if (
            previous_response_id is not None
            or conversation_id is not None
            or prompt is not None
        ):
            raise GMIValidationError(
                "GMI Router (/autoroute) does not support Responses-only server state "
                "(previous_response_id, conversation_id, or prompt)."
            )

    def _prepare_request(
        self,
        *,
        system_instructions: str | None,
        input_data: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        stream: bool,
        accept: str,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        previous_response_id: str | None,
        conversation_id: str | None,
        prompt: ResponsePromptParam | None,
    ) -> tuple[dict[str, Any], dict[str, str], float]:
        self._validate_request_features(
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        effective_timeout, extra_headers, extra_body = _resolve_router_model_settings(
            model_settings,
            default_timeout=self._config.timeout,
        )
        messages = _build_messages(system_instructions, input_data)
        body: dict[str, Any] = {
            "messages": messages,
            "mode": self._mode,
            "stream": stream,
            **extra_body,
        }
        headers = self._config.build_headers(include_auth=True)
        headers["Accept"] = accept
        headers.update(extra_headers)
        return body, headers, effective_timeout

    async def _record_routing_metadata(self, metadata: GMIRoutingMetadata) -> None:
        self.last_routing_metadata = metadata
        if self._on_routing_metadata is not None:
            result = self._on_routing_metadata(metadata)
            if inspect.isawaitable(result):
                await result

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> ModelResponse:
        del tracing  # Router responses do not emit external OpenAI trace payloads directly.
        body, headers, effective_timeout = self._prepare_request(
            system_instructions=system_instructions,
            input_data=input,
            model_settings=model_settings,
            stream=False,
            accept="application/json",
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

        parsed, resp_headers = await request_json_bounded(
            self._get_client(),
            "POST",
            self.endpoint_url,
            headers=headers,
            timeout=effective_timeout,
            secrets=self._config.secrets,
            service="GMI Router",
            context="GMI Router (/autoroute)",
            json_body=body,
        )
        content, model_id, routing_map = _extract_non_streaming_content_and_model(parsed)

        header_rec_id = resp_headers.get("x-recommendation-id")
        metadata = GMIRoutingMetadata.from_payload(
            routing_map,
            fallback_model=model_id,
            header_recommendation_id=header_rec_id,
        )
        await self._record_routing_metadata(metadata)

        usage = build_agents_usage(parsed.get("usage"))
        output_msg = ResponseOutputMessage(
            id=FAKE_RESPONSES_ID,
            content=[
                ResponseOutputText(
                    annotations=[],
                    text=content,
                    type="output_text",
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )
        raw_request_id = resp_headers.get("x-request-id") or metadata.recommendation_id
        request_id = (
            redact_credentials(raw_request_id, secrets=self._config.secrets)
            if raw_request_id is not None
            else None
        )
        return ModelResponse(
            output=[output_msg],
            usage=usage,
            response_id=None,
            request_id=request_id,
        )

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        del tracing
        body, headers, effective_timeout = self._prepare_request(
            system_instructions=system_instructions,
            input_data=input,
            model_settings=model_settings,
            stream=True,
            accept="text/event-stream",
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )

        client = self._get_client()
        try:
            stream_ctx = client.stream(
                "POST",
                self.endpoint_url,
                json=body,
                headers=headers,
                follow_redirects=False,
                timeout=effective_timeout,
            )
            response = await stream_ctx.__aenter__()
        except httpx.HTTPError as exc:
            raise map_transport_error(
                exc, secrets=self._config.secrets, service="GMI Router"
            ) from None

        try:
            if 300 <= response.status_code < 400:
                raise map_http_status_error(
                    response.status_code,
                    b"",
                    headers=dict(response.headers),
                    secrets=self._config.secrets,
                    service="GMI Router",
                ) from None

            if response.status_code < 200 or response.status_code >= 300:
                error_bytes = await read_bounded_error_body(response)
                raise map_http_status_error(
                    response.status_code,
                    error_bytes,
                    headers=dict(response.headers),
                    secrets=self._config.secrets,
                    service="GMI Router",
                ) from None

            state = _RouterStreamState(
                model_label=self.model,
                header_rec_id=response.headers.get("x-recommendation-id"),
                secrets=self._config.secrets,
            )

            sse_iter = iter_sse_events_from_bytes(
                response.aiter_bytes(),
                context="GMI Router stream",
            )
            while True:
                try:
                    event_name, data_str = await sse_iter.__anext__()
                except StopAsyncIteration:
                    break
                except GMICloudError:
                    raise
                except httpx.HTTPError as exc:
                    safe_msg = redact_credentials(
                        str(exc).strip(), secrets=self._config.secrets
                    )
                    exc_name = type(exc).__name__
                    detail = f": {safe_msg}" if safe_msg else "."
                    raise GMIStreamError(
                        f"GMI Router stream interrupted ({exc_name}){detail}"
                    ) from None

                events, notify_meta = state.process_sse_event(event_name, data_str)
                if notify_meta is not None:
                    await self._record_routing_metadata(notify_meta)
                for ev in events:
                    yield ev
                if state.saw_done:
                    break

            if not state.saw_done and not state.saw_finish_reason:
                raise GMIStreamError(
                    "GMI Router stream ended before receiving [DONE] or a finish_reason."
                )

            full_text = "".join(state.text_chunks)
            if not full_text and not state.reported_model:
                raise GMIInvalidResponseError(
                    "GMI Router stream completed without content or model metadata."
                )

            fallback_meta = state.build_fallback_metadata()
            if fallback_meta is not None:
                await self._record_routing_metadata(fallback_meta)

            for ev in state.build_completion_events():
                yield ev
        finally:
            await stream_ctx.__aexit__(None, None, None)
