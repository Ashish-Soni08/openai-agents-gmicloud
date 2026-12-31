"""Guarded live verification script for openai-agents-gmicloud.

Refuses to issue any billed API calls unless invoked with the exact
``--confirm-live`` flag (argparse flag abbreviation is disabled).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

import httpx
from agents import Agent, RunConfig, Runner

from openai_agents_gmicloud import (
    DEFAULT_MODEL,
    GMICloudConfig,
    GMICloudModelProvider,
    GMIRouterModel,
    RoutingMode,
)

DEFAULT_MAX_CALLS = 4
PLANNED_CALLS = 4  # list_models + 1 Inference Engine run + 2 Router runs (cost, balanced)


class VerificationFailure(RuntimeError):
    """Raised when a live verification check fails validation or budget limits."""


def build_parser() -> argparse.ArgumentParser:
    """Create a strict CLI parser with flag abbreviation disabled."""
    parser = argparse.ArgumentParser(
        prog="verify_live.py",
        description=(
            "Run live smoke checks against GMI Cloud Inference Engine and GMI Router. "
            "Requires exact --confirm-live."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        default=False,
        help="Required confirmation flag acknowledging live API requests.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Inference Engine model ID to test (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=DEFAULT_MAX_CALLS,
        help=(
            "Up-front local budget tripwire limiting total API requests "
            f"(default: {DEFAULT_MAX_CALLS})."
        ),
    )
    return parser


def _require_non_empty_text(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise VerificationFailure(f"{label} returned empty or non-text output.")
    return value.strip()


async def run_live_verification(
    *,
    model_id: str = DEFAULT_MODEL,
    max_calls: int = DEFAULT_MAX_CALLS,
    config: GMICloudConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, str]:
    """Execute bounded live checks against Inference Engine and GMI Router."""
    if max_calls <= 0:
        raise VerificationFailure("--max-calls must be a positive integer.")
    if max_calls < PLANNED_CALLS:
        raise VerificationFailure(
            f"Budget tripwire: verification plans {PLANNED_CALLS} calls, "
            f"which exceeds --max-calls={max_calls}."
        )

    resolved_config = config if config is not None else GMICloudConfig.from_env()
    calls_used = 0

    def consume_budget(step: str) -> None:
        nonlocal calls_used
        calls_used += 1
        if calls_used > max_calls:
            raise VerificationFailure(
                f"Budget tripwire exceeded at step {step!r} ({calls_used} > {max_calls})."
            )

    summary: dict[str, str] = {}

    async with GMICloudModelProvider(
        config=resolved_config,
        http_client=http_client,
    ) as provider:
        # 1. Verify GET /models
        consume_budget("list_models")
        models = await provider.list_models()
        if not models:
            raise VerificationFailure("list_models() returned an empty model catalog.")
        first_model_id = models[0].id.strip()
        if not first_model_id:
            raise VerificationFailure("list_models() returned an entry with an empty model ID.")
        summary["catalog_count"] = str(len(models))

        # 2. Verify Inference Engine via Runner.run()
        consume_budget("inference_engine")
        ie_agent = Agent(
            name="GMI Inference Smoke",
            instructions="Reply with a short plain-text acknowledgement.",
            model=model_id,
        )
        ie_result = await Runner.run(
            ie_agent,
            "Reply with the single word: OK",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        summary["inference_output"] = _require_non_empty_text(
            ie_result.final_output, label="Inference Engine Runner.run()"
        )

        # 3 & 4. Verify GMI Router (/autoroute) in cost and balanced modes
        router_modes: tuple[RoutingMode, ...] = ("cost", "balanced")
        for mode in router_modes:
            consume_budget(f"router_{mode}")
            router_model = GMIRouterModel(
                mode=mode,
                config=resolved_config,
                http_client=http_client,
            )
            try:
                router_agent = Agent(
                    name=f"GMI Router Smoke ({mode})",
                    instructions="Reply briefly in plain text.",
                    model=router_model,
                )
                router_result = await Runner.run(
                    router_agent,
                    "Say hello in three words.",
                    run_config=RunConfig(tracing_disabled=True),
                )
                text = _require_non_empty_text(
                    router_result.final_output,
                    label=f"GMIRouterModel(mode={mode!r}) Runner.run()",
                )
                meta = router_model.last_routing_metadata
                if meta is None or not meta.selected_model or not meta.selected_model.strip():
                    raise VerificationFailure(
                        f"GMIRouterModel(mode={mode!r}) did not report "
                        "a non-empty selected_model."
                    )
                if meta.selected_mode is not None and meta.selected_mode != mode:
                    raise VerificationFailure(
                        f"GMIRouterModel(mode={mode!r}) returned mismatched "
                        f"selected_mode={meta.selected_mode!r}."
                    )
                summary[f"router_{mode}_model"] = meta.selected_model
                summary[f"router_{mode}_output"] = text
            finally:
                await router_model.close()

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.confirm_live:
        print(
            "Refusing to run live API calls without exact --confirm-live flag.",
            file=sys.stderr,
        )
        return 2

    try:
        summary = asyncio.run(
            run_live_verification(
                model_id=args.model,
                max_calls=args.max_calls,
            )
        )
    except Exception as exc:
        print(f"Live verification failed: {exc}", file=sys.stderr)
        return 1

    print("Live verification passed:")
    for key, val in summary.items():
        print(f"  {key}: {val}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
