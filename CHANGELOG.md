# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added
- `GMICloudModelProvider` implementing OpenAI Agents SDK `ModelProvider` for GMI Cloud Inference Engine (`https://api.gmi-serving.com/v1`) and GMI Router (`POST /autoroute`).
- `GMIChatCompletionsModel` wrapping `OpenAIChatCompletionsModel` with credential-scrubbed error mapping.
- `GMIRouterModel` implementing OpenAI Agents SDK `Model` (`get_response` and SSE `stream_response`) for `cost`, `balanced`, and `quality` routing modes, typed `GMIRoutingMetadata`, `X-Recommendation-ID` header fallback, and `on_routing_metadata` callbacks.
- `GMICloudConfig` with environment resolution (`GMI_API_KEY`, `GMI_ORG_ID`, `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`), strict header/URL validation, and credential redaction.
- `list_models()` for Inference Engine model discovery with strict UTF-8 and JSON schema validation.
- Curated GMI Cloud model ID constants (`MODEL_DEEPSEEK_V4_FLASH`, `MODEL_DEEPSEEK_V4_PRO`, `MODEL_KIMI_K3`, `MODEL_GLM_5_3_FLASH`, `MODEL_QWEN_3_8_MAX`).
- Runnable examples and a guarded live verification script (`scripts/verify_live.py`).
