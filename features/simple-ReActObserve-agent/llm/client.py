from typing import TypeVar, overload

import requests
from pydantic import BaseModel, ValidationError

from config import DEFAULT_MODEL, MAX_TOKENS, OPENAI_API_KEY


T = TypeVar("T", bound=BaseModel)
MAX_RETRIES = 3


class OpenAIChatClient:
    @classmethod
    def _strict_json_schema(cls, schema: dict) -> dict:
        return cls._normalize_schema(schema)

    @classmethod
    def _normalize_schema(cls, value):
        if isinstance(value, list):
            return [cls._normalize_schema(item) for item in value]
        if not isinstance(value, dict):
            return value

        normalized = {key: cls._normalize_schema(item) for key, item in value.items()}
        if normalized.get("type") == "object" or "properties" in normalized:
            properties = normalized.get("properties", {})
            normalized["properties"] = properties
            normalized["required"] = list(properties)
            normalized["additionalProperties"] = False
        return normalized

    @overload
    def complete(self, prompt: str) -> str: ...
    @overload
    def complete(self, prompt: str, response_model: type[T]) -> T: ...

    def complete(self, prompt: str, response_model: type[T] | None = None) -> str | T:
        if not OPENAI_API_KEY:
            raise RuntimeError("OpenAI API key is not configured. Set OPENAI_API_KEY.")

        for attempt in range(MAX_RETRIES):
            content = self._complete_raw(prompt, response_model)
            if response_model is None:
                return content
            try:
                return response_model.model_validate_json(content)
            except ValidationError as error:
                if attempt == MAX_RETRIES - 1:
                    raise RuntimeError(
                        f"LLM response did not match "
                        f"{response_model.__name__}: {error}"
                    ) from error
                prompt = (
                    f"{prompt}\n\n"
                    "Your previous response was invalid. Return valid JSON only.\n"
                    f"Validation errors: {error}"
                )

    def _complete_raw(self, prompt: str, response_model: type[BaseModel] | None) -> str:
        try:
            response_format = {"type": "json_object"}
            if response_model is not None:
                response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": self._strict_json_schema(response_model.model_json_schema()),
                    },
                }

            json_payload = {
                "model": DEFAULT_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": MAX_TOKENS,
                "response_format": response_format,
            }

            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                },
                json=json_payload,
                timeout=30,
            )
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                detail = response.text or str(error)
                raise RuntimeError(
                    f"OpenAI API returned HTTP {response.status_code}: {detail}"
                ) from error

            content = response.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Completion content was not a string")
            return content.strip()
        except RuntimeError:
            raise
        except requests.RequestException as error:
            raise RuntimeError(f"Error calling OpenAI API: {error}") from error
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                f"Unexpected response from OpenAI API: {error}"
            ) from error
