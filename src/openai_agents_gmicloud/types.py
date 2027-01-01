"""Typed data models and curated model constants for GMI Cloud."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .exceptions import GMIInvalidResponseError

RoutingMode = Literal["cost", "balanced", "quality"]
VALID_ROUTING_MODES: frozenset[str] = frozenset({"cost", "balanced", "quality"})

MODEL_DEEPSEEK_V4_FLASH = "deepseek-ai/DeepSeek-V4-Flash-0731"
MODEL_DEEPSEEK_V4_PRO = "deepseek-ai/DeepSeek-V4-Pro"
MODEL_KIMI_K3 = "moonshotai/kimi-k3"
MODEL_GLM_5_3_FLASH = "zai-org/GLM-5.3-Flash"
MODEL_QWEN_3_8_MAX = "Qwen/Qwen3.8-Max"

DEFAULT_MODEL = MODEL_DEEPSEEK_V4_FLASH

CURATED_MODELS: tuple[str, ...] = (
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_DEEPSEEK_V4_PRO,
    MODEL_KIMI_K3,
    MODEL_GLM_5_3_FLASH,
    MODEL_QWEN_3_8_MAX,
)


def _optional_non_empty_str(value: Any) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


@dataclass(frozen=True)
class GMIRoutingMetadata:
    """Routing decision metadata returned by GMI Router (/autoroute)."""

    selected_model: str | None = None
    task_type: str | None = None
    selected_mode: str | None = None
    fallback_models: tuple[str, ...] = ()
    recommendation_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(
        cls,
        payload: Mapping[str, Any] | None,
        *,
        fallback_model: str | None = None,
        header_recommendation_id: str | None = None,
    ) -> GMIRoutingMetadata:
        """Build routing metadata from a JSON payload with optional header fallback."""
        data: dict[str, Any] = dict(payload) if isinstance(payload, Mapping) else {}

        selected_model = _optional_non_empty_str(data.get("selected_model"))
        if selected_model is None:
            selected_model = _optional_non_empty_str(fallback_model)

        task_type = _optional_non_empty_str(data.get("task_type"))
        selected_mode = _optional_non_empty_str(data.get("selected_mode"))

        raw_fallbacks = data.get("fallback_models")
        fallbacks: list[str] = []
        if isinstance(raw_fallbacks, list):
            for entry in raw_fallbacks:
                parsed_entry = _optional_non_empty_str(entry)
                if parsed_entry is not None:
                    fallbacks.append(parsed_entry)

        recommendation_id = _optional_non_empty_str(data.get("recommendation_id"))
        if recommendation_id is None:
            recommendation_id = _optional_non_empty_str(header_recommendation_id)

        return cls(
            selected_model=selected_model,
            task_type=task_type,
            selected_mode=selected_mode,
            fallback_models=tuple(fallbacks),
            recommendation_id=recommendation_id,
            raw=data,
        )

    def merge(self, other: GMIRoutingMetadata) -> GMIRoutingMetadata:
        """Merge a later partial metadata frame without discarding earlier fields."""
        merged_raw = dict(self.raw)
        for key, value in other.raw.items():
            if value is not None:
                merged_raw[key] = value
        return GMIRoutingMetadata(
            selected_model=other.selected_model or self.selected_model,
            task_type=other.task_type or self.task_type,
            selected_mode=other.selected_mode or self.selected_mode,
            fallback_models=other.fallback_models or self.fallback_models,
            recommendation_id=other.recommendation_id or self.recommendation_id,
            raw=merged_raw,
        )

    def semantic_key(
        self,
    ) -> tuple[str | None, str | None, str | None, tuple[str, ...], str | None]:
        """Return the tuple of normalized routing fields for deduplicating callbacks."""
        return (
            self.selected_model,
            self.task_type,
            self.selected_mode,
            self.fallback_models,
            self.recommendation_id,
        )


@dataclass(frozen=True)
class GMIModelInfo:
    """Metadata for a single model returned by GET /models."""

    id: str
    owned_by: str | None = None
    object: str = "model"
    created: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> GMIModelInfo:
        """Validate and parse a model entry from the Inference Engine model catalog."""
        if not isinstance(data, Mapping):
            raise GMIInvalidResponseError("Model entry in /models response must be an object.")

        model_id = _optional_non_empty_str(data.get("id"))
        if model_id is None:
            raise GMIInvalidResponseError(
                "Model entry in /models response is missing a non-empty 'id' field."
            )

        owned_by = _optional_non_empty_str(data.get("owned_by"))
        obj_type = _optional_non_empty_str(data.get("object")) or "model"

        created_raw = data.get("created")
        created: int | None = None
        if isinstance(created_raw, int) and not isinstance(created_raw, bool):
            created = created_raw

        return cls(
            id=model_id,
            owned_by=owned_by,
            object=obj_type,
            created=created,
            raw=dict(data),
        )
