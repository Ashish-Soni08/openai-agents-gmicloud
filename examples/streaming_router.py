"""Streaming GMI Router (/autoroute) example using Runner.run_streamed()."""

from __future__ import annotations

import asyncio

from agents import Agent, RunConfig, Runner
from openai.types.responses import ResponseTextDeltaEvent

from openai_agents_gmicloud import GMIRouterModel


async def main() -> None:
    async with GMIRouterModel(mode="cost") as model:
        agent = Agent(
            name="Streaming Router Agent",
            instructions="Keep your reply concise.",
            model=model,
        )
        streamed = Runner.run_streamed(
            agent,
            "Write a short haiku about clean error handling.",
            run_config=RunConfig(tracing_disabled=True),
        )
        async for event in streamed.stream_events():
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                print(event.data.delta, end="", flush=True)
        print()
        if model.last_routing_metadata is not None:
            meta = model.last_routing_metadata
            print(
                f"Routed to {meta.selected_model} (recommendation_id={meta.recommendation_id})"
            )


if __name__ == "__main__":
    asyncio.run(main())
