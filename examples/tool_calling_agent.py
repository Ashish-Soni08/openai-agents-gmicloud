"""Function tool calling example using GMI Cloud Inference Engine."""

from __future__ import annotations

import asyncio

from agents import Agent, RunConfig, Runner, function_tool

from openai_agents_gmicloud import MODEL_DEEPSEEK_V4_FLASH, GMICloudModelProvider


@function_tool
def convert_celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature in Celsius to Fahrenheit."""
    return round((celsius * 9 / 5) + 32, 2)


async def main() -> None:
    async with GMICloudModelProvider() as provider:
        agent = Agent(
            name="Temperature Helper",
            instructions="Use the provided tool whenever a temperature conversion is needed.",
            model=MODEL_DEEPSEEK_V4_FLASH,
            tools=[convert_celsius_to_fahrenheit],
        )
        result = await Runner.run(
            agent,
            "What is 25 degrees Celsius in Fahrenheit?",
            run_config=RunConfig(model_provider=provider, tracing_disabled=True),
        )
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())
