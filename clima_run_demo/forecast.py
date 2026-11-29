"""Look up a city and its hourly forecast using Open-Meteo."""
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from math import isfinite
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import json

UTC = timezone.utc
GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
FORECAST_DAYS = 16


class WeatherUnavailable(Exception):
    """The provider did not return usable weather data."""


def _fetch(url, params):
    try:
        with urlopen(f"{url}?{urlencode(params)}", timeout=6) as response:
            data = json.loads(response.read(262145))
        if not isinstance(data, dict) or data.get("error"):
            raise ValueError("Weather provider returned an error")
        return data
    except (OSError, ValueError) as exc:
        raise WeatherUnavailable from exc


def find_places(query):
    query = query.strip()
    if not 2 <= len(query) <= 100:
        raise ValueError("Enter a city or postal code.")
    name, *regions = [part.strip() for part in query.split(",")]
    candidates = {}
    for spelling in dict.fromkeys([name, "".join(name.split())]):
        data = _fetch(GEOCODING, {"name": spelling, "count": 30, "language": "en"})
        for place in data.get("results", []):
            region_names = {str(place.get(key, "")).casefold() for key in ("admin1", "country", "country_code")}
            if all(region.casefold() in region_names for region in regions if region):
                candidates[place.get("id", (place.get("latitude"), place.get("longitude")))] = place
    compact = "".join(name.casefold().split())
    ranked = sorted(candidates.values(), key=lambda p: "".join(p["name"].casefold().split()) != compact)
    return [
        {
            "label": ", ".join(p[field] for field in ("name", "admin1", "country") if p.get(field)),
            "latitude": round(p["latitude"], 4),
            "longitude": round(p["longitude"], 4),
            "timezone": p["timezone"],
            "country": p.get("country_code", ""),
        }
        for p in ranked[:12] if p.get("timezone") and "latitude" in p and "longitude" in p
    ]


def _start_time(params, zone, now):
    if params.get("now") == "1":
        return now.replace(second=0, microsecond=0)
    if params.get("timestamp"):
        start = datetime.fromtimestamp(int(params["timestamp"]), UTC)
    else:
        local = datetime.strptime(params["start"], "%Y-%m-%dT%H:%M")
        choices = {
            local.replace(tzinfo=zone, fold=fold).astimezone(UTC)
            for fold in (0, 1)
        }
        choices = {dt for dt in choices if dt.astimezone(zone).replace(tzinfo=None) == local}
        if len(choices) != 1:
            raise ValueError("Choose a different local time. This hour changes when clocks move.")
        start = choices.pop()
    if start < now.replace(second=0, microsecond=0):
        raise ValueError("Choose a run time in the future.")
    return start


def coordinates(params):
    latitude, longitude = float(params["latitude"]), float(params["longitude"])
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Choose a valid location.")
    return latitude, longitude


def location_zone(params):
    latitude, longitude = coordinates(params)
    data = _fetch(FORECAST, {"latitude": latitude, "longitude": longitude,
                             "timezone": "auto", "forecast_days": 1, "daily": "temperature_2m_max"})
    if not data.get("timezone"):
        raise WeatherUnavailable
    return {"timezone": data["timezone"]}


def lookup_forecast(params, now=None):
    now = now or datetime.now(UTC)
    latitude, longitude = coordinates(params)
    minutes = float(params.get("duration", 1))
    if not 1 <= minutes <= 1440:
        raise ValueError("Enter a planned duration between 1 and 1440 minutes.")
    try:
        zone = ZoneInfo(params["timezone"])
    except ZoneInfoNotFoundError as exc:
        raise ValueError("Choose a location with a valid time zone.") from exc
    start = _start_time(params, zone, now)
    finish = start + timedelta(minutes=minutes)
    days_ahead = (finish.date() - now.date()).days
    if days_ahead >= FORECAST_DAYS:
        available_on = finish.date() - timedelta(days=FORECAST_DAYS - 1)
        return {"status": "out_of_range", "available_on": available_on.isoformat()}
    data = _fetch(FORECAST, {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m,relative_humidity_2m",
        "timezone": "GMT",
        "timeformat": "unixtime",
        "forecast_days": days_ahead + 1,
    })
    try:
        hourly = data["hourly"]
        times = hourly["time"]
        first = bisect_right(times, start.timestamp()) - 1
        last = bisect_right(times, finish.timestamp()) - 1
        if first < 0 or finish.timestamp() >= times[last] + 3600:
            raise ValueError("Incomplete forecast")
        timeline = []
        temperature_sum = humidity_sum = 0.0
        for i in range(first, last + 1):
            if i > first and times[i] != times[i - 1] + 3600:
                raise ValueError("Missing forecast hour")
            temp = float(hourly["temperature_2m"][i])
            rh = float(hourly["relative_humidity_2m"][i])
            if not isfinite(temp) or not 0 <= rh <= 100:
                raise ValueError("Invalid forecast values")
            at = max(start.timestamp(), times[i])
            weight = min(finish.timestamp(), times[i] + 3600) - at
            temperature_sum += weight * temp
            humidity_sum += weight * rh
            timeline.append({"at": datetime.fromtimestamp(at, zone).isoformat(),
                             "temperature": temp, "humidity": rh})
        end = finish.astimezone(zone).isoformat()
        if timeline[-1]["at"] != end:
            timeline.append({**timeline[-1], "at": end})
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise WeatherUnavailable from exc
    seconds = (finish - start).total_seconds()
    return {"status": "forecast", "start": start.astimezone(zone).isoformat(),
            "finish": end, "timeline": timeline, "temperature": temperature_sum / seconds,
            "humidity": humidity_sum / seconds}
