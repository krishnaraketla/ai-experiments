import requests

from config import OPENWEATHERMAP_API_KEY


class WeatherTool:
    def name(self) -> str:
        return "weather"

    def description(self) -> str:
        return (
            "Get the current weather for a location, "
            "for example 'New York' or 'Kolkata'."
        )

    def use(self, arguments: str) -> str:
        location = arguments.strip()
        if not location:
            return "Error: A location is required, for example 'New York'."

        if not OPENWEATHERMAP_API_KEY:
            return (
                "Error: OpenWeatherMap API key is not configured. "
                "Set OPENWEATHERMAP_API_KEY."
            )

        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={
                    "q": location,
                    "appid": OPENWEATHERMAP_API_KEY,
                    "units": "metric",
                },
                timeout=10,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            return f"Error: Could not get weather for '{location}': {error}"
        data = response.json()
        try:
            weather = data["weather"][0]["description"]
            temp = data["main"]["temp"]
            feels_like = data["main"]["feels_like"]
            humidity = data["main"]["humidity"]
        except (KeyError, IndexError, TypeError):
            return f"Error: Unexpected weather response for '{location}'."
        return (
            f"The weather in {location} is {weather}, "
            f"with a temperature of {temp}°C "
            f"(feels like {feels_like}°C) and {humidity}% humidity."
        )
