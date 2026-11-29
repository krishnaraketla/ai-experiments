from pathlib import Path
from typing import Protocol

from config import MAX_MEMORY_SIZE, MAX_TOOL_ITERATIONS
from agent.models import AgentDecision
from agent.tools import Tool

AGENT_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "agent.md"


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str:
        ...


class Agent:
    def __init__(self, llm_client: LLMClient, tools: tuple[Tool, ...] = ()) -> None:
        self.llm_client = llm_client
        self.tools = list(tools)
        self.memory: list[str] = []
        self.max_memory = MAX_MEMORY_SIZE
        self.agent_prompt = AGENT_PROMPT_PATH.read_text(encoding="utf-8").strip()

    def add_tool(self, tool: Tool) -> None:
        self.tools.append(tool)

    def _remember(self, *entries: str) -> None:
        self.memory.extend(entries)
        self.memory = self.memory[-self.max_memory :]

    def run(self, user_input: str) -> str:
        context = [*self.memory, f"User: {user_input}"]
        tool_descriptions = "\n".join(
            f"- {tool.name()}: {tool.description()}" for tool in self.tools
        )
        context.append(self.agent_prompt)

        tool_calls = 0
        while True:
            # REASON
            prompt = (
                "\n".join(context)
                + f"\nAvailable tools:\n{tool_descriptions}\n"
            )
            response = AgentDecision.model_validate_json(
                self.llm_client.complete(prompt)
            )

            if response.action == "finish":
                if response.answer is None:
                    raise ValueError("A finish decision must include an answer")
                self._remember(f"User: {user_input}", f"Agent: {response.answer}")
                return response.answer

            if not response.tool_calls:
                raise ValueError("A tools decision must include at least one tool call")
            if tool_calls + len(response.tool_calls) > MAX_TOOL_ITERATIONS:
                return "Error: Maximum tool iterations reached."

            available_tools = {tool.name(): tool for tool in self.tools}
            requested_tools = []
            for call in response.tool_calls:
                tool = available_tools.get(call.name)
                if tool is None:
                    raise ValueError(f"Unknown tool: {call.name}")
                requested_tools.append((call, tool))

            for call, tool in requested_tools:
                result = tool.use(call.args)
                context.append(f"Tool call: {call.name}({call.args})")
                context.append(f"Observation: {result}")
                tool_calls += 1
