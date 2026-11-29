import json
import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
