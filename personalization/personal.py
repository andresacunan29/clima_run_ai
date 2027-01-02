"""Test on personal Apple Watch runs that no model trained on, then look at recovery.

    python3 -m personalization.personal ALL_RUNNERS.csv.gz APPLE_V2_FOLDER

The recovery part asks whether sleep, HRV, resting heart rate or heat explain what the
model misses. With this few runs it is a hint at best. Every link tested is reported.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import add_calendar, clean, history_table, load_all_runners, runner_lines, split_runners
from .evaluate import OUTPUT, fit_main
from .models import individual_line

TARGET = "average_hr"
SIZES = (0, 5, 10, 25)
SCORE_FROM = 25
ASLEEP = "HKCategoryValueSleepAnalysisAsleep"


def number(column):
    return pd.to_numeric(column.astype("string").str.split().str[0], errors="coerce")


def from_watch(source):
    """Apple writes the watch name with a non-breaking space."""
    return source.str.replace("\xa0", " ").str.contains("Apple Watch", na=False)


def load_runs(folder):
    raw = pd.read_csv(folder / "runs.csv")
    raw = raw[from_watch(raw["source"])]
    runs = pd.DataFrame({
        "runner": "personal", "start": pd.to_datetime(raw["start"], utc=True), "minutes": raw["minutes"],
        "pace": raw["minutes"] / number(raw["DistanceWalkingRunning_sum"]), "average_hr": number(raw["HeartRate_average"]),
        "temperature_c": (number(raw["WeatherTemperature"]) - 32) / 1.8,
        "humidity_percent": number(raw["WeatherHumidity"]) / 100,
        # Rough area only, for season and local hour.
        "latitude": 29.75, "longitude": -82.25})
    distance_km = number(raw["DistanceWalkingRunning_sum"]) * 1.609344
    runs["climb"] = number(raw["ElevationAscended"]) / 100 / distance_km
    return clean(add_calendar(runs))


def nightly(folder):
    """One value per morning. Sleep comes from Oura only, so no night is counted twice."""
    daily = pd.read_csv(folder / "daily_records.csv")
    start, end = pd.to_datetime(daily["start"], utc=True), pd.to_datetime(daily["end"], utc=True)
    watch = from_watch(daily["source"])
    # A night belongs to the date it ends on, in the eastern time zone.
    date = end.dt.tz_convert("America/New_York").dt.date
    sleep = daily["kind"].eq("sleep") & daily["source"].eq("Oura") & daily["value"].str.startswith(ASLEEP, na=False)
    hour = start.dt.tz_convert("America/New_York").dt.hour
    values = pd.to_numeric(daily["value"], errors="coerce")
    hrv = daily["kind"].eq("hrv_ms") & watch & hour.lt(9)
    resting = daily["kind"].eq("resting_hr") & watch
    return pd.DataFrame({
        "sleep_hours": ((end - start).dt.total_seconds() / 3600)[sleep].groupby(date[sleep]).sum(),
        "overnight_hrv": values[hrv].groupby(date[hrv]).median(),
        "resting_hr": values[resting].groupby(date[resting]).mean()})


def interval(errors, block=4, draws=5000, seed=0):
    """Resample short blocks of runs, since runs close in time are alike."""
    n = len(errors)
    starts = np.random.default_rng(seed).integers(0, n, (draws, -(-n // block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return [round(float(v), 2) for v in np.percentile(errors[index].mean(axis=1), [2.5, 97.5])]


def accuracy(own, prior, model, average):
    report = {}
    for size in SIZES:
        table = history_table(own, TARGET, size, prior, SCORE_FROM)
        guesses = {"shared model": model.predict(own, table), "population average": np.full(len(table), average)}
        if size:
            guesses["own recent average"] = table["past_hr"].to_numpy()
            guesses["own line only"] = individual_line(own, table, TARGET, size)
        for name, guess in guesses.items():
            miss = np.abs(guess - table[TARGET].to_numpy())
            report.setdefault(name, {})[str(size)] = {"mean": round(float(miss.mean()), 2), "interval_95": interval(miss)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitrec", type=Path)
    parser.add_argument("apple", type=Path)
    args = parser.parse_args()
    train, _ = split_runners(load_all_runners(args.fitrec))
    own = load_runs(args.apple)
    prior = runner_lines(train, TARGET)
    model = fit_main(train, TARGET, prior)
    average = train.groupby("runner")[TARGET].mean().mean()
    report = {"usable_runs": len(own), "scored_runs": len(own) - SCORE_FROM,
              "mae_bpm": accuracy(own, prior, model, average)}
    table = history_table(own, TARGET, 10, prior)
    table["missed_by"] = table[TARGET] - model.predict(own, table)
    nights = nightly(args.apple)
    day = table["start"].dt.tz_convert("America/New_York").dt.date
    for name in ("sleep_hours", "overnight_hrv"):
        table[name] = day.map(nights[name])
    # The watch's resting value for today includes today, so use yesterday's.
    table["resting_hr"] = (day - pd.Timedelta(days=1)).map(nights["resting_hr"])
    report["links_with_what_the_model_missed"] = {}
    for name in ("sleep_hours", "overnight_hrv", "resting_hr", "temperature_c", "humidity_percent"):
        pair = table[[name, "missed_by"]].dropna().astype(float)
        if len(pair) < 10:
            report["links_with_what_the_model_missed"][name] = {"runs": len(pair)}
            continue
        rng = np.random.default_rng(0)
        draws = [spearmanr(pair.iloc[rng.integers(0, len(pair), len(pair))]).statistic for _ in range(2000)]
        report["links_with_what_the_model_missed"][name] = {
            "runs": len(pair), "rank_correlation": round(float(spearmanr(pair).statistic), 2),
            "interval_95": [round(float(v), 2) for v in np.nanpercentile(draws, [2.5, 97.5])]}
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "personal_runs.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
