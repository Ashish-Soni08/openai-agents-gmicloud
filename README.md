# openai-agents-gmicloud

Standalone [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) provider for **GMI Cloud Inference Engine** (`https://api.gmi-serving.com/v1`) and **GMI Router** (`POST /autoroute`).

## What it provides

- **`GMICloudModelProvider`**: Drop-in `ModelProvider` for `RunConfig(model_provider=GMICloudModelProvider())`. Resolves any GMI Cloud Inference Engine model ID (with or without a `gmicloud/` prefix) and routes `autoroute`, `autoroute:cost`, `autoroute:balanced`, and `autoroute:quality` directly to `GMIRouterModel`.
- **`GMIRouterModel`**: Implements the OpenAI Agents SDK `Model` interface (`get_response` and SSE `stream_response`) against GMI Router `POST /autoroute`, capturing `GMIRoutingMetadata` (`selected_model`, `task_type`, `selected_mode`, `fallback_models`, `recommendation_id`) with `X-Recommendation-ID` header fallback and optional `on_routing_metadata` callbacks.
- **`list_models()`**: Lists available Inference Engine models with strict UTF-8 and JSON validation.
- **Credential-safe error handling**: Validates header values and base URLs up front, disables HTTP redirects across all default clients (and requires `follow_redirects=False` on custom `http_client` instances), caps non-2xx error body reads at 64 KiB, and scrubs API keys, organization IDs, and Bearer tokens from mapped exceptions and tracebacks.

## Installation

Install directly from GitHub while `0.1.0` is being prepared for PyPI:

```bash
pip install git+https://github.com/Ashish-Soni08/openai-agents-gmicloud.git
```

Requires Python 3.11 or newer.

## Configuration

Set your GMI Cloud API key in the environment:

```bash
export GMI_API_KEY="your-gmi-api-key"
# Optional:
export GMI_ORG_ID="your-organization-id"
export GMI_BASE_URL="https://api.gmi-serving.com/v1"
export GMI_ROUTER_BASE_URL="https://console.gmicloud.ai/api/v1/ie/recommendation"
```

You can also construct `GMICloudConfig` explicitly and pass it to `GMICloudModelProvider` or `GMIRouterModel`.

**Timeout note:** The default client timeout is `120.0` seconds. GMI Router non-streaming requests support up to a 10-minute server window, so pass a higher `timeout` (for example `timeout=600.0`) if you run long non-streaming `/autoroute` calls.

## Quickstart: Inference Engine

```python
import asyncio

from agents import Agent, RunConfig, Runner
from openai_agents_gmicloud import GMICloudModelProvider, MODEL_DEEPSEEK_V4_FLASH


async def main() -> None:
    async with GMICloudModelProvider() as provider:
        agent = Agent(
            name="GMI Assistant",
            instructions="Answer clearly and concisely.",
            model=MODEL_DEEPSEEK_V4_FLASH,
        )
        result = await Runner.run(
            agent,
            "Give three practical tips for profiling async Python code.",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


asyncio.run(main())
```

Curated model constants exported by the package:

- `MODEL_DEEPSEEK_V4_FLASH` (`deepseek-ai/DeepSeek-V4-Flash-0731`)
- `MODEL_DEEPSEEK_V4_PRO` (`deepseek-ai/DeepSeek-V4-Pro`)
- `MODEL_KIMI_K3` (`moonshotai/kimi-k3`)
- `MODEL_GLM_5_3_FLASH` (`zai-org/GLM-5.3-Flash`)
- `MODEL_QWEN_3_8_MAX` (`Qwen/Qwen3.8-Max`)

You can also pass any model ID returned by `await provider.list_models()`, with or without a `gmicloud/` prefix.

## Quickstart: Tool calling

Inference Engine models wrap `OpenAIChatCompletionsModel`, so function tools, handoffs, and structured outputs work through the standard OpenAI Agents SDK interfaces:

```python
import asyncio

from agents import Agent, RunConfig, Runner, function_tool
from openai_agents_gmicloud import GMICloudModelProvider, MODEL_DEEPSEEK_V4_FLASH


@function_tool
def convert_celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature in Celsius to Fahrenheit."""
    return round((celsius * 9 / 5) + 32, 2)


async def main() -> None:
    async with GMICloudModelProvider() as provider:
        agent = Agent(
            name="Converter",
            instructions="Use tools for temperature conversions.",
            model=MODEL_DEEPSEEK_V4_FLASH,
            tools=[convert_celsius_to_fahrenheit],
        )
        result = await Runner.run(
            agent,
            "What is 22.5 C in Fahrenheit?",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


asyncio.run(main())
```

## Quickstart: GMI Router (`/autoroute`)

Use `autoroute`, `autoroute:cost`, `autoroute:balanced`, or `autoroute:quality` with `GMICloudModelProvider`, or instantiate `GMIRouterModel` directly:

```python
import asyncio

from agents import Agent, RunConfig, Runner
from openai_agents_gmicloud import GMICloudModelProvider, GMIRoutingMetadata


def log_route(meta: GMIRoutingMetadata) -> None:
    print(
        f"Routed to {meta.selected_model} "
        f"(mode={meta.selected_mode}, task={meta.task_type}, id={meta.recommendation_id})"
    )


async def main() -> None:
    async with GMICloudModelProvider(on_routing_metadata=log_route) as provider:
        agent = Agent(
            name="Routed Assistant",
            instructions="Be direct and accurate.",
            model="autoroute:balanced",
        )
        result = await Runner.run(
            agent,
            "Summarize the difference between TCP and UDP in two sentences.",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


asyncio.run(main())
```

### Streaming with GMI Router

`GMIRouterModel` translates GMI Router SSE frames into OpenAI Agents SDK stream events so `Runner.run_streamed()` works end to end:

```python
import asyncio

from agents import Agent, RunConfig, Runner
from openai.types.responses import ResponseTextDeltaEvent
from openai_agents_gmicloud import GMIRouterModel


async def main() -> None:
    async with GMIRouterModel(mode="cost") as model:
        agent = Agent(name="Streaming Router", instructions="Keep answers brief.", model=model)
        streamed = Runner.run_streamed(
            agent,
            "Write a haiku about reliable distributed systems.",
            run_config=RunConfig(tracing_disabled=True),
        )
        async for event in streamed.stream_events():
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                print(event.data.delta, end="", flush=True)
        print()
        if model.last_routing_metadata is not None:
            print("Selected model:", model.last_routing_metadata.selected_model)


asyncio.run(main())
```

### Capabilities and limitations

| Capability | Inference Engine (`GMIChatCompletionsModel`) | GMI Router (`GMIRouterModel`) |
| --- | --- | --- |
| Non-streaming (`Runner.run`) | Supported | Supported |
| Streaming (`Runner.run_streamed`) | Supported | Supported |
| Function tools & handoffs | Supported | Not supported (raises `GMIValidationError`) |
| Structured output schemas | Supported | Not supported (raises `GMIValidationError`) |
| `ModelSettings` (`temperature`, `max_tokens`, `top_p`, etc.) | Supported | Unsupported generation fields raise `GMIValidationError`; `timeout`, `extra_headers`, and `extra_body` are honored |
| Responses server state (`conversation_id`, `previous_response_id`, `prompt`) | Not supported | Not supported (raises `GMIValidationError`) |

**Lifecycle & `ModelSettings` notes:**

- `GMIRouterModel` only sends `messages`, `mode`, `stream`, and caller-supplied `ModelSettings.extra_body` fields to `POST /autoroute`, while honoring `ModelSettings.timeout`, non-reserved `ModelSettings.extra_headers`, and runner-managed `retry` / `preserve_raw_usage`. Unsupported generation parameters raise `GMIValidationError` instead of being silently ignored, and streamed `Response` objects leave `temperature`, `top_p`, and `reasoning` as `None`.
- `create_gmi_model()` returns a closeable `GMIChatCompletionsModel` or `GMIRouterModel` (`async with create_gmi_model(...) as model:` or `await model.aclose()`). Owned HTTP pools automatically rebind to the active event loop across repeated `Runner.run_sync()` / `asyncio.run()` calls.

## Error handling

All provider exceptions inherit from `GMICloudError`:

- `GMIConfigError`: Missing or invalid API key, header value, base URL, timeout, or retry setting.
- `GMIValidationError`: Invalid routing mode, unsupported router feature (such as tools or handoffs on `/autoroute`), or invalid model name.
- `GMIAuthError`: HTTP 401 or 403 from GMI Cloud.
- `GMIRateLimitError`: HTTP 429 from GMI Cloud (exposes `retry_after` when present).
- `GMIAPIError`: Other non-2xx HTTP responses.
- `GMITransportError`: Network errors, timeouts, or refused HTTP redirects.
- `GMIInvalidResponseError`: Invalid UTF-8, malformed JSON, empty 200 JSON, or missing required fields.
- `GMIStreamError`: Malformed SSE frames, mid-stream error events, or truncated streams.

All mapped exceptions scrub API keys and Bearer tokens before raising and detach raw transport exception chains (`raise ... from None`).

## Live verification

`scripts/verify_live.py` verifies `list_models()`, Inference Engine `Runner.run()`, and `GMIRouterModel` (`cost` and `balanced`) against live GMI Cloud endpoints. It refuses to make network calls unless you pass the exact `--confirm-live` flag (flag abbreviation is disabled):

```bash
GMI_API_KEY="your-gmi-api-key" python scripts/verify_live.py --confirm-live
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
mypy src/openai_agents_gmicloud scripts/verify_live.py
pytest -v
```

## Releasing

Releases are automated via `.github/workflows/release.yml` using PyPI OIDC Trusted Publishing (`environment: pypi`):

1. Update `version` in `pyproject.toml`, `__version__` in `src/openai_agents_gmicloud/__init__.py`, and `CHANGELOG.md`.
2. Push a matching annotated tag (for example `v0.1.0`).
3. The workflow builds the wheel and sdist, runs `twine check --strict dist/*`, verifies the tag matches `pyproject.toml`, publishes to PyPI, and creates the GitHub Release with attached artifacts.

You can test the packaging pipeline without publishing via the `Release` workflow's manual dispatch (`dry_run: true`).
