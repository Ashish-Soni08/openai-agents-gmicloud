"""Internal SSE stream state and OpenAI Agents event synthesis for GMI Router."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from agents.items import TResponseStreamEvent
from agents.models.fake_id import FAKE_RESPONSES_ID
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
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from ._config import redact_credentials
from .exceptions import GMIStreamError
from .types import GMIRoutingMetadata


def parse_usage_counts(payload: Any) -> tuple[int, int, int] | None:
    """Extract normalized ``(input_tokens, output_tokens, total_tokens)`` if present."""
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


def build_agents_usage(usage_payload: Any) -> Usage:
    """Build an OpenAI Agents SDK ``Usage`` object from a GMI Router usage mapping."""
    counts = parse_usage_counts(usage_payload)
    if counts is None:
        return Usage(requests=1)
    in_tok, out_tok, tot_tok = counts
    return Usage(
        requests=1,
        input_tokens=in_tok,
        output_tokens=out_tok,
        total_tokens=tot_tok,
    )


def build_response_usage(usage_payload: Any) -> ResponseUsage | None:
    """Build an OpenAI Responses ``ResponseUsage`` object from a GMI Router usage mapping."""
    counts = parse_usage_counts(usage_payload)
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


class _RouterStreamState:
    """Tracks GMI Router SSE stream parsing and OpenAI Agents stream event synthesis."""

    def __init__(
        self,
        *,
        model_label: str,
        header_rec_id: str | None,
        secrets: tuple[str, ...],
    ) -> None:
        self._model_label = model_label
        self._header_rec_id = header_rec_id
        self._secrets = secrets
        self._seq = 0
        self.started = False
        self.saw_done = False
        self.saw_finish_reason = False
        self.reported_model: str | None = None
        self.usage_payload: Any = None
        self.text_chunks: list[str] = []
        self.routing_metadata: GMIRoutingMetadata | None = None
        self._last_notified_meta_key: (
            tuple[str | None, str | None, str | None, tuple[str, ...], str | None] | None
        ) = None
        # Do not echo unsent generation settings onto synthetic streamed Response objects.
        self._base_response = Response(
            id=FAKE_RESPONSES_ID,
            created_at=time.time(),
            model=model_label,
            object="response",
            output=[],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            top_p=None,
            temperature=None,
            reasoning=None,
        )

    def _next_seq(self) -> int:
        current = self._seq
        self._seq += 1
        return current

    def ensure_started(self) -> list[TResponseStreamEvent]:
        if self.started:
            return []
        self.started = True
        in_progress_msg = ResponseOutputMessage(
            id=FAKE_RESPONSES_ID,
            content=[],
            role="assistant",
            status="in_progress",
            type="message",
        )
        return [
            ResponseCreatedEvent(
                response=self._base_response,
                sequence_number=self._next_seq(),
                type="response.created",
            ),
            ResponseOutputItemAddedEvent(
                item=in_progress_msg,
                output_index=0,
                sequence_number=self._next_seq(),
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
                sequence_number=self._next_seq(),
                type="response.content_part.added",
            ),
        ]

    def process_sse_event(
        self, event_name: str | None, data_str: str
    ) -> tuple[list[TResponseStreamEvent], GMIRoutingMetadata | None]:
        stripped = data_str.strip()
        if event_name == "error":
            safe_err = redact_credentials(stripped[:512], secrets=self._secrets)
            detail = f": {safe_err}" if safe_err else "."
            raise GMIStreamError(f"GMI Router stream error{detail}") from None

        if not stripped:
            return [], None
        if stripped == "[DONE]":
            self.saw_done = True
            return [], None

        try:
            frame = json.loads(stripped)
        except json.JSONDecodeError:
            raise GMIStreamError("GMI Router stream emitted malformed JSON frame.") from None

        if not isinstance(frame, Mapping):
            raise GMIStreamError("GMI Router stream emitted a non-object JSON frame.") from None

        if frame.get("error") is not None:
            err_obj = frame["error"]
            if isinstance(err_obj, Mapping) and isinstance(err_obj.get("message"), str):
                err_text = str(err_obj["message"])
            else:
                err_text = str(err_obj)
            safe_err = redact_credentials(err_text.strip()[:512], secrets=self._secrets)
            raise GMIStreamError(f"GMI Router stream error: {safe_err}") from None

        frame_model = frame.get("model")
        if isinstance(frame_model, str) and frame_model.strip():
            self.reported_model = frame_model.strip()

        if frame.get("usage") is not None:
            self.usage_payload = frame["usage"]

        notify_metadata = self._update_routing_metadata(event_name, frame)
        delta_text = self._extract_delta_text(frame)
        out_events: list[TResponseStreamEvent] = []
        if delta_text:
            out_events.extend(self.ensure_started())
            self.text_chunks.append(delta_text)
            out_events.append(
                ResponseTextDeltaEvent(
                    content_index=0,
                    delta=delta_text,
                    item_id=FAKE_RESPONSES_ID,
                    logprobs=[],
                    output_index=0,
                    sequence_number=self._next_seq(),
                    type="response.output_text.delta",
                )
            )
        return out_events, notify_metadata

    def _update_routing_metadata(
        self, event_name: str | None, frame: Mapping[str, Any]
    ) -> GMIRoutingMetadata | None:
        routing_payload: Mapping[str, Any] | None = None
        if event_name == "routing_metadata":
            nested = frame.get("routing_metadata")
            routing_payload = nested if isinstance(nested, Mapping) else frame
        elif isinstance(frame.get("routing_metadata"), Mapping):
            routing_payload = frame["routing_metadata"]

        if routing_payload is None:
            return None

        incoming = GMIRoutingMetadata.from_payload(
            routing_payload,
            fallback_model=self.reported_model,
            header_recommendation_id=self._header_rec_id,
        )
        merged = (
            incoming if self.routing_metadata is None else self.routing_metadata.merge(incoming)
        )
        self.routing_metadata = merged
        if merged.selected_model is not None:
            self.reported_model = merged.selected_model
        meta_key = merged.semantic_key()
        if meta_key != self._last_notified_meta_key:
            self._last_notified_meta_key = meta_key
            return merged
        return None

    def _extract_delta_text(self, frame: Mapping[str, Any]) -> str | None:
        choices = frame.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, Mapping):
                finish_reason = first.get("finish_reason")
                if isinstance(finish_reason, str) and finish_reason.strip():
                    self.saw_finish_reason = True
                delta = first.get("delta")
                if isinstance(delta, Mapping):
                    content = delta.get("content")
                    if isinstance(content, str):
                        return content
            return None

        delta = frame.get("delta")
        if isinstance(delta, Mapping):
            content = delta.get("content")
            if isinstance(content, str):
                return content

        msg = frame.get("message")
        if isinstance(msg, Mapping):
            content = msg.get("content")
            if isinstance(content, str):
                return content

        return None

    def build_fallback_metadata(self) -> GMIRoutingMetadata | None:
        if self.routing_metadata is not None:
            return None
        if self.reported_model is None and self._header_rec_id is None:
            return None
        fallback_meta = GMIRoutingMetadata.from_payload(
            None,
            fallback_model=self.reported_model,
            header_recommendation_id=self._header_rec_id,
        )
        self.routing_metadata = fallback_meta
        return fallback_meta

    def build_completion_events(self) -> list[TResponseStreamEvent]:
        full_text = "".join(self.text_chunks)
        events = self.ensure_started()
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
        final_response = self._base_response.model_copy(
            update={
                "model": self.reported_model or self._model_label,
                "output": [completed_msg],
                "usage": build_response_usage(self.usage_payload),
            }
        )
        events.extend(
            [
                ResponseTextDoneEvent(
                    content_index=0,
                    item_id=FAKE_RESPONSES_ID,
                    logprobs=[],
                    output_index=0,
                    sequence_number=self._next_seq(),
                    text=full_text,
                    type="response.output_text.done",
                ),
                ResponseContentPartDoneEvent(
                    content_index=0,
                    item_id=FAKE_RESPONSES_ID,
                    output_index=0,
                    part=completed_part,
                    sequence_number=self._next_seq(),
                    type="response.content_part.done",
                ),
                ResponseOutputItemDoneEvent(
                    item=completed_msg,
                    output_index=0,
                    sequence_number=self._next_seq(),
                    type="response.output_item.done",
                ),
                ResponseCompletedEvent(
                    response=final_response,
                    sequence_number=self._next_seq(),
                    type="response.completed",
                ),
            ]
        )
        return events
