"""OpenAI Agents SDK provider for GMI Cloud Inference Engine and GMI Router."""

from __future__ import annotations

from ._config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAX_RETRIES,
    DEFAULT_ROUTER_BASE_URL,
    DEFAULT_TIMEOUT,
    GMICloudConfig,
    redact_credentials,
    validate_base_url,
    validate_header_value,
)
from .exceptions import (
    GMIAPIError,
    GMIAuthError,
    GMICloudError,
    GMIConfigError,
    GMIInvalidResponseError,
    GMIRateLimitError,
    GMIStreamError,
    GMITransportError,
    GMIValidationError,
)
from .provider import (
    GMIChatCompletionsModel,
    GMICloudModelProvider,
    create_gmi_client,
    create_gmi_model,
)
from .router_model import GMIRouterModel, RoutingMetadataCallback
from .types import (
    CURATED_MODELS,
    DEFAULT_MODEL,
    MODEL_DEEPSEEK_V4_FLASH,
    MODEL_DEEPSEEK_V4_PRO,
    MODEL_GLM_5_3_FLASH,
    MODEL_KIMI_K3,
    MODEL_QWEN_3_8_MAX,
    VALID_ROUTING_MODES,
    GMIModelInfo,
    GMIRoutingMetadata,
    RoutingMode,
)

__version__ = "0.1.0"

__all__ = [
    "CURATED_MODELS",
    "DEFAULT_BASE_URL",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MODEL",
    "DEFAULT_ROUTER_BASE_URL",
    "DEFAULT_TIMEOUT",
    "MODEL_DEEPSEEK_V4_FLASH",
    "MODEL_DEEPSEEK_V4_PRO",
    "MODEL_GLM_5_3_FLASH",
    "MODEL_KIMI_K3",
    "MODEL_QWEN_3_8_MAX",
    "VALID_ROUTING_MODES",
    "GMIAPIError",
    "GMIAuthError",
    "GMIChatCompletionsModel",
    "GMICloudConfig",
    "GMICloudError",
    "GMICloudModelProvider",
    "GMIConfigError",
    "GMIInvalidResponseError",
    "GMIModelInfo",
    "GMIRateLimitError",
    "GMIRouterModel",
    "GMIRoutingMetadata",
    "GMIStreamError",
    "GMITransportError",
    "GMIValidationError",
    "RoutingMetadataCallback",
    "RoutingMode",
    "__version__",
    "create_gmi_client",
    "create_gmi_model",
    "redact_credentials",
    "validate_base_url",
    "validate_header_value",
]
