"""Add recorded weather from Open-Meteo to past runs.

Only an approximate location (0.25 degree grid) and dates are sent. No heart rate,
names, or runner numbers. Replies are cached so reruns make no new requests.
Weather data by Open-Meteo, CC BY 4.0.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FIELDS = {"temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_percent",
          "dew_point_2m": "dew_point_c", "wind_speed_10m": "wind_kmh", "shortwave_radiation": "sunlight_wm2"}
FULL_YEAR_FROM = 25


def _get(params, cache):
    path = cache / (hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())
    for attempt in range(5):
        try:
            with urlopen(f"{ARCHIVE}?{urlencode(params)}", timeout=90) as response:
                data = json.load(response)["hourly"]
            path.write_text(json.dumps(data))
            return data
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(20 if isinstance(error, HTTPError) and error.code == 429 else 2 ** attempt)
    return None


def add_weather(runs, cache, progress=False, largest=None):
    """Average the hours each run touched. A run without a full reply keeps missing values.

    With `largest`, only the places and years holding the most runs are requested.
    """
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    runs = runs.copy()
    cell = [(runs[c] * 4).round() / 4 for c in ("latitude", "longitude")]
    groups = list(runs.groupby([*cell, runs["start"].dt.year]))
    if largest:
        groups = sorted(groups, key=lambda item: -len(item[1]))[:largest]
    result = pd.DataFrame(np.nan, index=runs.index, columns=list(FIELDS.values()))
    jobs = []
    for (latitude, longitude, year), group in groups:
        base = {"latitude": latitude, "longitude": longitude, "hourly": ",".join(FIELDS), "timezone": "UTC"}
        if len(group) >= FULL_YEAR_FROM:
            jobs.append((base | {"start_date": f"{year}-01-01", "end_date": f"{year + 1}-01-01"}, group.index))
            continue
        for index, run in group.iterrows():
            end = run["start"] + pd.Timedelta(minutes=run["minutes"])
            jobs.append((base | {"start_date": str(run["start"].date()), "end_date": str(end.date())}, [index]))
    with ThreadPoolExecutor(6) as pool:
        replies = pool.map(lambda job: _get(job[0], cache), jobs)
        for done, ((_, members), data) in enumerate(zip(jobs, replies)):
            if progress and done % 100 == 0:
                print(done, "of", len(jobs), flush=True)
            if data is None:
                continue
            hours = pd.DataFrame({name: data[field] for field, name in FIELDS.items()},
                                 index=pd.to_datetime(data["time"], utc=True), dtype=float)
            for index in members:
                start = runs.at[index, "start"]
                window = hours.loc[start.floor("h"):start + pd.Timedelta(minutes=runs.at[index, "minutes"])]
                if len(window) and window.notna().all().all():
                    result.loc[index] = window.mean()
    return runs.join(result)


if __name__ == "__main__":
    from .data import load_all_runners

    table = add_weather(load_all_runners(sys.argv[1]), Path(sys.argv[2]).parent / "weather_cache", True, 250)
    table[["runner", "start", *FIELDS.values()]].to_pickle(sys.argv[2])
