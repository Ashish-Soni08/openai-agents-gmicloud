"""Basic OpenAI Agents SDK example using GMI Cloud Inference Engine."""

from __future__ import annotations

import asyncio

from agents import Agent, RunConfig, Runner

from openai_agents_gmicloud import MODEL_DEEPSEEK_V4_FLASH, GMICloudModelProvider


async def main() -> None:
    async with GMICloudModelProvider() as provider:
        agent = Agent(
            name="GMI Assistant",
            instructions="Answer clearly and concisely.",
            model=MODEL_DEEPSEEK_V4_FLASH,
        )
        result = await Runner.run(
            agent,
            "Explain how Python asyncio tasks differ from OS threads in three bullet points.",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
