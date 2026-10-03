"""
ice/butler_tools.py
───────────────────
Instant local tools for the butler persona.
Handles: time, weather, and calendar event creation.

These run BEFORE the planner, giving sub-100ms responses for
simple factual queries — no AI round-trip needed.
"""

from __future__ import annotations

import re
import datetime
from loguru import logger

# ── Time ─────────────────────────────────────────────────────────────────────

_TIME_PATTERNS = [
    r"what(?:'s| is) the time",
    r"what time is it",
    r"tell me the time",
    r"current time",
]

def is_time_query(text: str) -> bool:
    t = text.lower().strip()
    return any(re.search(p, t) for p in _TIME_PATTERNS)

def get_time_response() -> str:
    now = datetime.datetime.now()
    hour = now.strftime("%I").lstrip("0") or "12"
    minute = now.strftime("%M")
    ampm = now.strftime("%p").lower()
    day = now.strftime("%A")
    date = f"{now.day} {now.strftime('%B')}"

    if minute == "00":
        time_str = f"{hour} o'clock {ampm}"
    elif minute == "30":
        time_str = f"half past {hour}"
    elif minute == "15":
        time_str = f"quarter past {hour}"
    else:
        time_str = f"{hour}:{minute} {ampm}"

    return f"It is {time_str}, {day} the {date}, sir."


_DATE_PATTERNS = [
    r"current date",
    r"today(?:'s)? date",
    r"what day is it",
    r"what(?:'s| is) today",
]


def is_date_query(text: str) -> bool:
    t = text.lower().strip()
    return any(re.search(p, t) for p in _DATE_PATTERNS)


def get_date_response() -> str:
    now = datetime.datetime.now()
    return f"Today is {now.strftime('%A, %d %B %Y')}."


# ── Weather ────────────────────────────────────────────────────────────────────

_WEATHER_PATTERNS = [
    r"what(?:'s| is) the weather",
    r"how(?:'s| is) the weather",
    r"weather today",
    r"weather right now",
    r"is it (going to )?(rain|sunny|cold|hot|windy)",
    r"temperature (today|right now|outside)",
    r"current weather",
    r"weather (in|at|for) (?P<city>[a-zA-Z ]+)",
]

_CITY_PATTERN = re.compile(r"weather (?:in|at|for) ([a-zA-Z ]+)", re.IGNORECASE)

def is_weather_query(text: str) -> bool:
    t = text.lower().strip()
    return any(re.search(p, t) for p in _WEATHER_PATTERNS)

def get_weather_response(text: str) -> str:
    """Fetch weather using wttr.in — free, no API key needed."""
    import httpx

    # Extract city name from the query
    city = "auto"
    match = _CITY_PATTERN.search(text)
    if match:
        city = match.group(1).strip()
    
    city_label = city if city != "auto" else "your location"
    
    try:
        url = f"https://wttr.in/{city.replace(' ', '+')}?format=j1"
        response = httpx.get(url, timeout=8.0)
        data = response.json()
        
        current = data["current_condition"][0]
        temp_c = current["temp_C"]
        feels_c = current["FeelsLikeC"]
        desc = current["weatherDesc"][0]["value"]
        humidity = current["humidity"]
        
        area = data.get("nearest_area", [{}])[0]
        area_name = area.get("areaName", [{}])[0].get("value", city_label)
        
        # Butler-style natural language
        responses = [
            f"Currently in {area_name}: {desc}, {temp_c}°C — feels like {feels_c}°C. Humidity is at {humidity}%, sir.",
            f"The weather in {area_name} is {desc.lower()} right now, {temp_c}°C with a feels-like of {feels_c}°C.",
        ]
        return responses[0]
        
    except Exception as e:
        logger.warning(f"[Butler] Weather fetch failed: {e}")
        return (
            f"I'm afraid I couldn't retrieve the weather for {city_label} at this moment, sir. "
            f"My apologies — please check your connection or try again shortly."
        )


# ── Calendar ───────────────────────────────────────────────────────────────────

_CALENDAR_PATTERNS = [
    r"add .+ to (my )?calendar",
    r"schedule (a|an|my) .+",
    r"remind me (to|about) .+",
    r"set (a|an) (reminder|meeting|appointment|event)",
    r"create (a|an) (event|meeting|appointment)",
    r"book (a|an) .+",
    r"plan (a|an) .+",
    r"put .+ on (my )?calendar",
]

def is_calendar_query(text: str) -> bool:
    t = text.lower().strip()
    return any(re.search(p, t) for p in _CALENDAR_PATTERNS)

def build_calendar_command(text: str) -> str:
    """Return a structured MCP calendar command from natural language."""
    # The actual parsing is done by the AI brain — we just route it correctly
    return f"calendar.create_event: {text}"


# ── Main dispatcher ────────────────────────────────────────────────────────────

def try_instant_response(text: str) -> str | None:
    """
    Check if the text is a simple factual query that can be answered instantly
    without any AI planning or MCP round-trips.
    Returns the response string if handled, None otherwise.
    """
    if is_date_query(text):
        logger.info("[Butler] Instant date response.")
        return get_date_response()

    if is_time_query(text):
        logger.info("[Butler] Instant time response.")
        return get_time_response()
    
    if is_weather_query(text):
        logger.info("[Butler] Instant weather response.")
        return get_weather_response(text)
    
    return None
