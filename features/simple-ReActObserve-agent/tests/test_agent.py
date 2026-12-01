import json
import unittest
from unittest.mock import patch

from agent import Agent
from agent.models import AgentDecision


class FakeLLM:
    def __init__(self, responses):
        self.responses = responses
        self.calls = 0

    def complete(self, prompt, response_model=None):
        response = self.responses[self.calls]
        self.calls += 1
        if response_model is not None:
            return response_model.model_validate_json(response)
        return response


class EchoTool:
    def name(self):
        return "echo"

    def description(self):
        return "Echo the input back"

    def use(self, arguments):
        return f"Echo: {arguments}"


class AgentTestCase(unittest.TestCase):
    def _agent_with_responses(self, responses):
        return Agent(llm_client=FakeLLM(responses), tools=(EchoTool(),))

    def _decision(self, **kwargs):
        return AgentDecision(**kwargs).model_dump_json()

    def test_finishes_with_answer(self):
        agent = self._agent_with_responses(
            [self._decision(action="finish", answer="Done")]
        )
        result = agent.run("Hello")
        self.assertEqual(result, "Done")
        self.assertEqual(agent.memory, ["User: Hello", "Agent: Done"])

    def test_calls_tool_then_finishes(self):
        agent = self._agent_with_responses(
            [
                self._decision(
                    action="tools",
                    tool_calls=[{"name": "echo", "args": "hi"}],
                ),
                self._decision(action="finish", answer="Echo: hi"),
            ]
        )
        result = agent.run("Say hi")
        self.assertEqual(result, "Echo: hi")
        self.assertEqual(agent.memory, ["User: Say hi", "Agent: Echo: hi"])

    def test_finish_without_answer_raises(self):
        agent = self._agent_with_responses(
            [self._decision(action="finish", answer=None)]
        )
        with self.assertRaises(ValueError):
            agent.run("Hello")

    def test_tool_results_are_added_to_context(self):
        agent = self._agent_with_responses(
            [
                self._decision(
                    action="tools",
                    tool_calls=[{"name": "echo", "args": "ping"}],
                ),
                self._decision(
                    action="tools",
                    tool_calls=[{"name": "echo", "args": "pong"}],
                ),
                self._decision(action="finish", answer="Echo: pong"),
            ]
        )
        result = agent.run("Ping pong")
        self.assertEqual(result, "Echo: pong")

        # A fake LLM that records its prompt lets us check the context.
        # The prompt must contain the second tool call's observation.
        class RecordingLLM(FakeLLM):
            def __init__(self, responses):
                super().__init__(responses)
                self.prompts = []

            def complete(self, prompt, response_model=None):
                self.prompts.append(prompt)
                return super().complete(prompt, response_model)

        recording_agent = self._agent_with_responses(
            [
                self._decision(
                    action="tools",
                    tool_calls=[{"name": "echo", "args": "ping"}],
                ),
                self._decision(action="finish", answer="Echo: ping"),
            ]
        )
        recording_agent.llm_client = RecordingLLM(
            recording_agent.llm_client.responses
        )
        self.assertEqual(recording_agent.run("Ping"), "Echo: ping")
        self.assertIn("Observation: Echo: ping", recording_agent.llm_client.prompts[-1])

    def test_unknown_tool_raises(self):
        agent = self._agent_with_responses(
            [
                self._decision(
                    action="tools",
                    tool_calls=[{"name": "unknown", "args": "x"}],
                )
            ]
        )
        with self.assertRaises(ValueError):
            agent.run("Hello")

    def test_tool_decision_without_calls_raises(self):
        agent = self._agent_with_responses(
            [self._decision(action="tools", tool_calls=[])]
        )
        with self.assertRaises(ValueError):
            agent.run("Hello")

    def test_max_tool_iterations_returns_error(self):
        responses = [
            self._decision(
                action="tools",
                tool_calls=[{"name": "echo", "args": f"call {i}"}],
            )
            for i in range(6)
        ]
        agent = self._agent_with_responses(responses)
        result = agent.run("Hello")
        self.assertEqual(result, "Error: Maximum tool iterations reached.")
        self.assertEqual(agent.llm_client.calls, 6)

    def test_memory_keeps_last_ten_entries(self):
        agent = self._agent_with_responses(
            [self._decision(action="finish", answer="ok")]
        )
        agent.memory = [f"entry {i}" for i in range(12)]
        agent.run("Hello")
        self.assertEqual(len(agent.memory), 10)
        self.assertEqual(agent.memory[0], "entry 4")


if __name__ == "__main__":
    unittest.main()
