"""OpenAI Agents SDK Model implementation backed by GMI Router (/autoroute)."""

from __future__ import annotations

import codecs
import inspect
import json
import time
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
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseContentPartAddedEvent,
    ResponseContentPartDoneEvent,
    ResponseCreatedEvent,
    ResponseOutputItemAddedEvent,
    ResponseOutputItemDoneEvent,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
    ResponseTextDoneEvent,
    ResponseUsage,
)
from openai.types.responses.response_prompt_param import ResponsePromptParam
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from ._config import GMICloudConfig, redact_credentials
from ._http import (
    decode_strict_json,
    map_http_status_error,
    map_transport_error,
    read_bounded_error_body,
)
from .exceptions import (
    GMICloudError,
    GMIInvalidResponseError,
    GMIStreamError,
    GMITransportError,
    GMIValidationError,
)
from .types import VALID_ROUTING_MODES, GMIRoutingMetadata, RoutingMode

RoutingMetadataCallback = Callable[[GMIRoutingMetadata], Awaitable[None] | None]

_SUPPORTED_MESSAGE_ROLES = frozenset({"system", "developer", "user", "assistant"})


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


def _parse_usage_counts(payload: Any) -> tuple[int, int, int] | None:
    if not isinstance(payload, Mapping):
        return None
    prompt = payload.get("prompt_tokens", payload.get("input_tokens"))
    completion = payload.get("completion_tokens", payload.get("output_tokens"))
    total = payload.get("total_tokens")

    def _to_non_neg_int(val: Any) -> int | None:
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
        return None

    in_tok = _to_non_neg_int(prompt)
    out_tok = _to_non_neg_int(completion)
    tot_tok = _to_non_neg_int(total)
    if in_tok is None and out_tok is None and tot_tok is None:
        return None
    resolved_in = in_tok or 0
    resolved_out = out_tok or 0
    resolved_tot = tot_tok if tot_tok is not None else resolved_in + resolved_out
    return resolved_in, resolved_out, resolved_tot


def _build_agents_usage(usage_payload: Any) -> Usage:
    counts = _parse_usage_counts(usage_payload)
    if counts is None:
        return Usage(requests=1)
    in_tok, out_tok, tot_tok = counts
    return Usage(
        requests=1,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
    )


def _build_response_usage(usage_payload: Any) -> ResponseUsage | None:
    counts = _parse_usage_counts(usage_payload)
    if counts is None:
        return None
    in_tok, out_tok, tot_tok = counts
    return ResponseUsage(
        input_tokens=in_tok,
        input_tokens_details=InputTokensDetails.model_validate(
            {"cached_tokens": 0, "cache_write_tokens": 0}
        ),
        output_tokens=out_tok,
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        total_tokens=tot_tok,
    )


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
    ) -> None:
        self._mode: RoutingMode = _validate_mode(mode)
        if config is not None:
            if any(v is not None for v in (api_key, organization_id, router_base_url, timeout)):
                self._config = GMICloudConfig(
                    api_key=api_key if api_key is not None else config.api_key,
                    organization_id=(
                        organization_id
                        if organization_id is not None
                        else config.organization_id
                    ),
                    base_url=config.base_url,
                    router_base_url=(
                        router_base_url
                        if router_base_url is not None
                        else config.router_base_url
                    ),
                    timeout=timeout if timeout is not None else config.timeout,
                    max_retries=config.max_retries,
                )
            else:
                self._config = config
        else:
            self._config = GMICloudConfig.from_env(
                api_key=api_key,
                organization_id=organization_id,
                router_base_url=router_base_url,
                timeout=timeout,
            )

        self.model: str = f"autoroute:{self._mode}"
        self._http_client: httpx.AsyncClient | None = http_client
        self._owns_client: bool = http_client is None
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
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(
                timeout=self._config.timeout,
                follow_redirects=False,
            )
            self._owns_client = True
        return self._http_client

    async def close(self) -> None:
        """Close the underlying HTTP client if owned by this model."""
        if self._owns_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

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

    def _build_request_body(
        self,
        *,
        messages: list[dict[str, str]],
        stream: bool,
        model_settings: ModelSettings,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": messages,
            "mode": self._mode,
            "stream": stream,
        }
        if isinstance(model_settings.extra_body, Mapping):
            for key, val in model_settings.extra_body.items():
                if key not in ("messages", "mode", "stream"):
                    payload[key] = val
        return payload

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
        self._validate_request_features(
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        messages = _build_messages(system_instructions, input)
        body = self._build_request_body(
            messages=messages,
            stream=False,
            model_settings=model_settings,
        )

        client = self._get_client()
        headers = self._config.build_headers(include_auth=True)
        headers["Accept"] = "application/json"

        try:
            response = await client.post(
                self.endpoint_url,
                json=body,
                headers=headers,
                follow_redirects=False,
                timeout=self._config.timeout,
            )
        except httpx.HTTPError as exc:
            raise map_transport_error(
                exc, secrets=self._config.secrets, service="GMI Router"
            ) from None

        if 300 <= response.status_code < 400:
            raise GMITransportError(
                f"GMI Router refused redirect (HTTP {response.status_code})."
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            raise map_http_status_error(
                response.status_code,
                response.content,
                headers=dict(response.headers),
                secrets=self._config.secrets,
                service="GMI Router",
            ) from None

        parsed = decode_strict_json(response.content, context="GMI Router (/autoroute)")
        content, model_id, routing_map = _extract_non_streaming_content_and_model(parsed)

        header_rec_id = response.headers.get("x-recommendation-id")
        metadata = GMIRoutingMetadata.from_payload(
            routing_map,
            fallback_model=model_id,
            header_recommendation_id=header_rec_id,
        )
        await self._record_routing_metadata(metadata)

        usage = _build_agents_usage(parsed.get("usage"))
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
        request_id = response.headers.get("x-request-id") or metadata.recommendation_id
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
        self._validate_request_features(
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        messages = _build_messages(system_instructions, input)
        body = self._build_request_body(
            messages=messages,
            stream=True,
            model_settings=model_settings,
        )

        client = self._get_client()
        headers = self._config.build_headers(include_auth=True)
        headers["Accept"] = "text/event-stream"

        try:
            stream_ctx = client.stream(
                "POST",
                self.endpoint_url,
                json=body,
                headers=headers,
                follow_redirects=False,
                timeout=self._config.timeout,
            )
            response = await stream_ctx.__aenter__()
        except httpx.HTTPError as exc:
            raise map_transport_error(
                exc, secrets=self._config.secrets, service="GMI Router"
            ) from None

        try:
            if 300 <= response.status_code < 400:
                raise GMITransportError(
                    f"GMI Router refused redirect (HTTP {response.status_code})."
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

            header_rec_id = response.headers.get("x-recommendation-id")
            created_at = time.time()
            seq = 0

            def next_seq() -> int:
                nonlocal seq
                current = seq
                seq += 1
                return current

            started = False
            saw_done = False
            saw_finish_reason = False
            saw_metadata = False
            reported_model: str | None = None
            usage_payload: Any = None
            text_chunks: list[str] = []

            base_response = Response(
                id=FAKE_RESPONSES_ID,
                created_at=created_at,
                model=self.model,
                object="response",
                output=[],
                parallel_tool_calls=False,
                tool_choice="auto",
                tools=[],
                top_p=model_settings.top_p,
                temperature=model_settings.temperature,
                reasoning=model_settings.reasoning,
            )

            async def _ensure_started() -> list[TResponseStreamEvent]:
                nonlocal started
                if started:
                    return []
                started = True
                in_progress_msg = ResponseOutputMessage(
                    id=FAKE_RESPONSES_ID,
                    content=[],
                    role="assistant",
                    status="in_progress",
                    type="message",
                )
                return [
                    ResponseCreatedEvent(
                        response=base_response,
                        sequence_number=next_seq(),
                        type="response.created",
                    ),
                    ResponseOutputItemAddedEvent(
                        item=in_progress_msg,
                        output_index=0,
                        sequence_number=next_seq(),
                        type="response.output_item.added",
                    ),
                    ResponseContentPartAddedEvent(
                        content_index=0,
                        item_id=FAKE_RESPONSES_ID,
                        output_index=0,
                        part=ResponseOutputText(
                            annotations=[],
                            text="",
                            type="output_text",
                        ),
                        sequence_number=next_seq(),
                        type="response.content_part.added",
                    ),
                ]

            decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
            line_buffer = ""
            current_event: str | None = None
            data_lines: list[str] = []

            async def _process_sse_event(
                event_name: str | None, data_str: str
            ) -> list[TResponseStreamEvent]:
                nonlocal saw_done, saw_finish_reason, saw_metadata
                nonlocal reported_model, usage_payload

                stripped = data_str.strip()
                if not stripped:
                    return []
                if stripped == "[DONE]":
                    saw_done = True
                    return []

                if event_name == "error":
                    safe_err = redact_credentials(stripped[:512], secrets=self._config.secrets)
                    raise GMIStreamError(f"GMI Router stream error: {safe_err}") from None

                try:
                    frame = json.loads(stripped)
                except json.JSONDecodeError:
                    raise GMIStreamError(
                        "GMI Router stream emitted malformed JSON frame."
                    ) from None

                if not isinstance(frame, Mapping):
                    raise GMIStreamError(
                        "GMI Router stream emitted a non-object JSON frame."
                    ) from None

                if frame.get("error") is not None:
                    err_obj = frame["error"]
                    if isinstance(err_obj, Mapping) and isinstance(err_obj.get("message"), str):
                        err_text = str(err_obj["message"])
                    else:
                        err_text = str(err_obj)
                    safe_err = redact_credentials(
                        err_text.strip()[:512], secrets=self._config.secrets
                    )
                    raise GMIStreamError(f"GMI Router stream error: {safe_err}") from None

                frame_model = frame.get("model")
                if isinstance(frame_model, str) and frame_model.strip():
                    reported_model = frame_model.strip()

                if frame.get("usage") is not None:
                    usage_payload = frame["usage"]

                # Handle routing_metadata either as a dedicated SSE event or embedded object.
                routing_payload: Mapping[str, Any] | None = None
                if event_name == "routing_metadata":
                    nested = frame.get("routing_metadata")
                    routing_payload = nested if isinstance(nested, Mapping) else frame
                elif isinstance(frame.get("routing_metadata"), Mapping):
                    routing_payload = frame["routing_metadata"]

                if routing_payload is not None:
                    metadata = GMIRoutingMetadata.from_payload(
                        routing_payload,
                        fallback_model=reported_model,
                        header_recommendation_id=header_rec_id,
                    )
                    if metadata.selected_model is not None:
                        reported_model = metadata.selected_model
                    saw_metadata = True
                    await self._record_routing_metadata(metadata)

                delta_text: str | None = None
                choices = frame.get("choices")
                if isinstance(choices, list) and choices:
                    first = choices[0]
                    if isinstance(first, Mapping):
                        if first.get("finish_reason") is not None:
                            saw_finish_reason = True
                        delta = first.get("delta")
                        if isinstance(delta, Mapping) and isinstance(delta.get("content"), str):
                            delta_text = delta["content"]
                elif isinstance(frame.get("delta"), Mapping):
                    delta = frame["delta"]
                    if isinstance(delta.get("content"), str):
                        delta_text = delta["content"]
                elif isinstance(frame.get("message"), Mapping):
                    msg = frame["message"]
                    if isinstance(msg.get("content"), str):
                        delta_text = msg["content"]

                out_events: list[TResponseStreamEvent] = []
                if delta_text:
                    out_events.extend(await _ensure_started())
                    text_chunks.append(delta_text)
                    out_events.append(
                        ResponseTextDeltaEvent(
                            content_index=0,
                            delta=delta_text,
                            item_id=FAKE_RESPONSES_ID,
                            logprobs=[],
                            output_index=0,
                            sequence_number=next_seq(),
                            type="response.output_text.delta",
                        )
                    )
                return out_events

            try:
                async for raw_chunk in response.aiter_bytes():
                    if not raw_chunk:
                        continue
                    try:
                        decoded = decoder.decode(raw_chunk, final=False)
                    except UnicodeDecodeError:
                        raise GMIInvalidResponseError(
                            "GMI Router stream emitted invalid UTF-8 bytes."
                        ) from None

                    line_buffer += decoded
                    while "\n" in line_buffer:
                        raw_line, line_buffer = line_buffer.split("\n", 1)
                        line = raw_line.rstrip("\r")
                        if not line:
                            if data_lines:
                                events = await _process_sse_event(
                                    current_event, "\n".join(data_lines)
                                )
                                current_event = None
                                data_lines = []
                                for ev in events:
                                    yield ev
                                if saw_done:
                                    break
                            else:
                                current_event = None
                        elif line.startswith(":"):
                            continue
                        elif line.startswith("event:"):
                            current_event = line[6:].strip() or None
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].lstrip(" "))
                    if saw_done:
                        break

                if not saw_done:
                    try:
                        tail = decoder.decode(b"", final=True)
                    except UnicodeDecodeError:
                        raise GMIInvalidResponseError(
                            "GMI Router stream ended with incomplete UTF-8 bytes."
                        ) from None
                    line_buffer += tail
                    if line_buffer:
                        for raw_line in line_buffer.splitlines():
                            line = raw_line.rstrip("\r")
                            if line.startswith("event:"):
                                current_event = line[6:].strip() or None
                            elif line.startswith("data:"):
                                data_lines.append(line[5:].lstrip(" "))
                    if data_lines:
                        events = await _process_sse_event(current_event, "\n".join(data_lines))
                        for ev in events:
                            yield ev
            except GMICloudError:
                raise
            except httpx.HTTPError as exc:
                safe_msg = redact_credentials(str(exc).strip(), secrets=self._config.secrets)
                exc_name = type(exc).__name__
                detail = f": {safe_msg}" if safe_msg else "."
                raise GMIStreamError(
                    f"GMI Router stream interrupted ({exc_name}){detail}"
                ) from None

            if not saw_done and not saw_finish_reason:
                raise GMIStreamError(
                    "GMI Router stream ended before receiving [DONE] or a finish_reason."
                )

            full_text = "".join(text_chunks)
            if not full_text and not reported_model:
                raise GMIInvalidResponseError(
                    "GMI Router stream completed without content or model metadata."
                )

            if not saw_metadata and (reported_model is not None or header_rec_id is not None):
                fallback_meta = GMIRoutingMetadata.from_payload(
                    None,
                    fallback_model=reported_model,
                    header_recommendation_id=header_rec_id,
                )
                await self._record_routing_metadata(fallback_meta)

            for ev in await _ensure_started():
                yield ev

            completed_part = ResponseOutputText(
                annotations=[],
                text=full_text,
                type="output_text",
            )
            completed_msg = ResponseOutputMessage(
                id=FAKE_RESPONSES_ID,
                content=[completed_part],
                role="assistant",
                status="completed",
                type="message",
            )

            yield ResponseTextDoneEvent(
                content_index=0,
                item_id=FAKE_RESPONSES_ID,
                logprobs=[],
                output_index=0,
                sequence_number=next_seq(),
                text=full_text,
                type="response.output_text.done",
            )
            yield ResponseContentPartDoneEvent(
                content_index=0,
                item_id=FAKE_RESPONSES_ID,
                output_index=0,
                part=completed_part,
                sequence_number=next_seq(),
                type="response.content_part.done",
            )
            yield ResponseOutputItemDoneEvent(
                item=completed_msg,
                output_index=0,
                sequence_number=next_seq(),
                type="response.output_item.done",
            )

            final_response = base_response.model_copy(
                update={
                    "model": reported_model or self.model,
                    "output": [completed_msg],
                    "usage": _build_response_usage(usage_payload),
                }
            )
            yield ResponseCompletedEvent(
                response=final_response,
                sequence_number=next_seq(),
                type="response.completed",
            )
        finally:
            await stream_ctx.__aexit__(None, None, None)
