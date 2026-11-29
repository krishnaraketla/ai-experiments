import os

# Configuration file for API keys and settings.

# OpenAI API Key - Get from https://platform.openai.com/
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# OpenWeatherMap API Key - Get from https://openweathermap.org/api
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")

# Agent settings
MAX_MEMORY_SIZE = 10
DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"
MAX_TOKENS = 150
MAX_TOOL_ITERATIONS = 5
