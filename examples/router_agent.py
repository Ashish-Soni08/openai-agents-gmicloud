"""Non-streaming GMI Router (/autoroute) example with routing metadata inspection."""

from __future__ import annotations

import asyncio

from agents import Agent, RunConfig, Runner

from openai_agents_gmicloud import GMICloudModelProvider, GMIRoutingMetadata


def handle_routing_metadata(metadata: GMIRoutingMetadata) -> None:
    print(
        f"[GMI Router] selected_model={metadata.selected_model} "
        f"mode={metadata.selected_mode} "
        f"task_type={metadata.task_type} "
        f"recommendation_id={metadata.recommendation_id}"
    )


async def main() -> None:
    async with GMICloudModelProvider(on_routing_metadata=handle_routing_metadata) as provider:
        agent = Agent(
            name="Routed Assistant",
            instructions="Provide accurate, concise answers.",
            model="autoroute:balanced",
        )
        result = await Runner.run(
            agent,
            "Compare SQLite and PostgreSQL for a small local CLI cache.",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
