from agent import Agent
from llm import OpenAIChatClient
from tools import TimeTool, WeatherTool


def main() -> None:
    agent = Agent(
        llm_client=OpenAIChatClient(),
        tools=(TimeTool(), WeatherTool()),
    )
    response = agent.run("What time is it in New York, and what's the weather like there?")
    print(f"Agent response: {response}")


if __name__ == "__main__":
    main()
