from datetime import datetime

import pytz


class TimeTool:
    def name(self) -> str:
        return "time"

    def description(self) -> str:
        return (
            "Get the current time for a timezone, "
            "for example 'America/New_York' or 'Asia/Kolkata'."
        )

    def use(self, arguments: str) -> str:
        timezone_name = arguments.strip()
        if not timezone_name:
            return "Error: A timezone is required, for example 'America/New_York'."

        try:
            timezone = pytz.timezone(timezone_name)
        except pytz.UnknownTimeZoneError:
            return f"Error: Unknown timezone '{timezone_name}'."
        now = datetime.now(timezone)
        return f"The current time in {timezone_name} is {now.strftime('%Y-%m-%d %H:%M:%S %Z')}."
