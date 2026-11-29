import requests

from config import DEFAULT_MODEL, MAX_TOKENS, OPENAI_API_KEY


class OpenAIChatClient:
    def complete(self, prompt: str) -> str:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OpenAI API key is not configured. Set OPENAI_API_KEY."
            )

        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                },
                json={
                    "model": DEFAULT_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": MAX_TOKENS,
                    "response_format": {"type": "json_object"},
                },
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
