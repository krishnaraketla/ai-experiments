import json
import unittest
from unittest.mock import patch

from agent.models import AgentDecision
from llm import OpenAIChatClient


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self.payload = payload or {"choices": [{"message": {"content": "done"}}]}
        self.status_code = status_code
        self.text = json.dumps(self.payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} error")


class OpenAIChatClientTestCase(unittest.TestCase):
    def setUp(self):
        self.patcher = patch("llm.client.requests.post")
        self.mock_post = self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.key_patcher = patch("llm.client.OPENAI_API_KEY", "test-key")
        self.key_patcher.start()
        self.addCleanup(self.key_patcher.stop)

    def test_complete_returns_content(self):
        self.mock_post.return_value = FakeResponse()
        client = OpenAIChatClient()
        self.assertEqual(client.complete("hello"), "done")
        _, kwargs = self.mock_post.call_args
        self.assertEqual(
            kwargs["json"],
            {
                "model": "gpt-4o-mini-2024-07-18",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 150,
                "response_format": {"type": "json_object"},
            },
        )

    def test_complete_raises_when_key_missing(self):
        with patch("llm.client.OPENAI_API_KEY", ""):
            with self.assertRaises(RuntimeError):
                OpenAIChatClient().complete("hello")

    def test_complete_raises_on_http_error(self):
        self.mock_post.return_value = FakeResponse(
            {"error": {"message": "bad request"}}, status_code=400
        )
        with self.assertRaises(RuntimeError):
            OpenAIChatClient().complete("hello")

    def test_complete_raises_on_unexpected_response(self):
        self.mock_post.return_value = FakeResponse(payload={"choices": []})
        with self.assertRaises(RuntimeError):
            OpenAIChatClient().complete("hello")

    def test_complete_returns_validated_model(self):
        self.mock_post.return_value = FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"action":"finish","answer":"Done"}'
                        }
                    }
                ]
            }
        )

        with patch("llm.client.OPENAI_API_KEY", "test-key"):
            response = OpenAIChatClient().complete(
                "hello", AgentDecision
            )

        self.assertIsInstance(response, AgentDecision)
        self.assertEqual(response.action, "finish")
        self.assertEqual(response.answer, "Done")

        _, kwargs = self.mock_post.call_args
        response_format = kwargs["json"]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(
            response_format["json_schema"]["schema"],
            OpenAIChatClient._strict_json_schema(
                AgentDecision.model_json_schema()
            ),
        )

    def test_complete_retries_invalid_model_response(self):
        invalid = FakeResponse(
            {
                "choices": [
                    {"message": {"content": '{"action":"invalid"}'}}
                ]
            }
        )
        valid = FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"action":"finish","answer":"Done"}'
                        }
                    }
                ]
            }
        )
        self.mock_post.side_effect = [invalid, valid]

        with patch("llm.client.OPENAI_API_KEY", "test-key"):
            response = OpenAIChatClient().complete(
                "hello", AgentDecision
            )

        self.assertEqual(response.answer, "Done")
        self.assertEqual(self.mock_post.call_count, 2)
        first_prompt = self.mock_post.call_args_list[0].kwargs["json"]["messages"][0]["content"]
        retry_prompt = self.mock_post.call_args_list[1].kwargs["json"]["messages"][0]["content"]
        self.assertEqual(first_prompt, "hello")
        self.assertIn("previous response was invalid", retry_prompt)

    def test_complete_raises_after_validation_retries_exhausted(self):
        invalid = FakeResponse(
            {
                "choices": [
                    {"message": {"content": '{"action":"invalid"}'}}
                ]
            }
        )
        self.mock_post.side_effect = [invalid, invalid, invalid]

        with patch("llm.client.OPENAI_API_KEY", "test-key"):
            with self.assertRaisesRegex(
                RuntimeError, "did not match AgentDecision"
            ):
                OpenAIChatClient().complete("hello", AgentDecision)

        self.assertEqual(self.mock_post.call_count, 3)


if __name__ == "__main__":
    unittest.main()
