"""Upcoming event listings. Times are local to the race."""
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo
import json

# Published editions, including races that use a different registration platform.
FEATURED = [
    ("Boston Marathon", "Marathon", 42.195, "2027-04-19", "", "Hopkinton, Massachusetts",
     42.23, -71.52, "www.baa.org/races/boston-marathon/"),
    ("OUC Orlando Half Marathon Weekend", "Half marathon", 21.0975, "2026-12-05", "07:15",
     "Orlando, Florida", 28.54, -81.37, "trackshack.com/events/ouc-orlando-half-marathon-weekend/"),
    ("OUC Orlando Half Marathon Weekend", "Lake Eola 5K", 5, "2026-12-06", "07:15",
     "Orlando, Florida", 28.54, -81.37, "trackshack.com/events/ouc-orlando-half-marathon-weekend/"),
]


def parts(value):
    value = str(value or "").strip()
    for fmt in ("%m/%d/%Y %H:%M", "%m/%d/%Y %I:%M %p", "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M", "%m/%d/%Y", "%Y-%m-%d", "%I:%M %p", "%H:%M"):
        try:
            result = datetime.strptime(value, fmt)
        except ValueError:
            continue
        return (result.date().isoformat() if "%Y" in fmt else "",
                result.strftime("%H:%M") if "%M" in fmt else "")
    return "", ""


def search_races(query):
    query = query.strip()
    if not 2 <= len(query) <= 100:
        raise ValueError("Enter at least two letters of the race name.")
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    events = []
    for name, event, km, day, clock, city, lat, lon, url in FEATURED:
        if day >= today and query.casefold() in (name + " " + event).casefold():
            events.append(dict(name=name, event=event, km=km, date=day, time=clock, city=city,
                               location=dict(label=city, latitude=lat, longitude=lon, timezone="America/New_York"),
                               url="https://" + url))
    params = urlencode(dict(name=query, format="json", events="T", include_event_days="T",
                            results_per_page=10, sort="date ASC"))
    try:
        with urlopen("https://api.runsignup.com/rest/races?" + params, timeout=4) as response:
            data = json.loads(response.read(1500000))
        if "races" not in data or not isinstance(data["races"], list):
            raise ValueError("Directory response unavailable")
        for item in data["races"]:
            race = item["race"]
            addr = race.get("address") or {}
            city = ", ".join(filter(None, [addr.get("city"), addr.get("state"), addr.get("country_code")]))
            days = {str(d["race_event_days_id"]): parts(d.get("start_date"))[0] for d in race.get("race_event_days") or []}
            for event in race.get("events") or [{}]:
                day, clock = parts(event.get("start_time"))
                day = day or days.get(str(event.get("race_event_days_id"))) or parts(race.get("next_date"))[0]
                if day and day < today:
                    continue
                events.append(dict(name=race["name"], event=event.get("name") or race["name"],
                                   distance=event.get("distance") or "", date=day or "", time=clock,
                                   city=city, search=addr.get("zipcode") or addr.get("city") or "",
                                   country=addr.get("country_code"), city_name=addr.get("city"),
                                   url=race.get("url") or ""))
    except (OSError, TypeError, KeyError, ValueError):
        return {"events": events, "directory_available": False}
    return {"events": events, "directory_available": True}
