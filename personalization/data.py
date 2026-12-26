"""Build one table of runs per runner, and describe each runner's recent history.

Every history number uses only runs that ended before the planned run started.
"""
import numpy as np
import pandas as pd

HISTORY_SIZES = (0, 5, 10, 25, 50, 100)
HALF_LIFE_DAYS = 30  # an older run counts half as much for every 30 days that passed
TARGETS = {"average_hr": "Average heart rate", "late_hr": "Last 10 minutes"}
PLAN = ["pace", "log_minutes"]
CALENDAR = ["summer", "local_hour_sin", "local_hour_cos"]
CONDITIONS = ["temperature_c", "humidity_percent", "dew_point_c", "wind_kmh", "sunlight_wm2"]
WEATHER = [*CONDITIONS, "warmer_than_recent"]
FORM = ["days_since_last", "minutes_7d", "minutes_28d"]
HISTORY = ["n_history", "past_hr", "past_pace", "past_log_minutes", "recent_hr", "similar_hr", "pace_change",
           "minutes_change", "bayes_hr"]


def clean(runs):
    """Same limits for every runner. They remove walks, very short runs, and sensor faults."""
    keep = (runs["minutes"].between(20, 300) & runs["pace"].between(4.5, 15)
            & runs["average_hr"].between(80, 210) & runs["start"].notna())
    if "hr_jumps" in runs:
        keep &= runs["hr_jumps"].fillna(0).eq(0)
    runs = runs[keep].sort_values(["runner", "start"]).drop_duplicates(["runner", "start"])
    return runs.reset_index(drop=True)


def load_fitrec(path):
    raw = pd.read_csv(path)
    raw = raw[raw["drift_bpm"].notna()]
    return clean(add_calendar(pd.DataFrame({
        "runner": raw["history_label"], "start": pd.to_datetime(raw["start_utc"], utc=True),
        "minutes": raw["duration_minutes"], "pace": raw["pace_min_mile"],
        "average_hr": (raw["first_half_hr_bpm"] + raw["second_half_hr_bpm"]) / 2,
        "late_hr": raw["late_hr_bpm"], "hr_jumps": raw["hr_jump_flags"],
        "latitude": raw["weather_latitude"], "longitude": raw["weather_longitude"]})))


def load_apple(path, latitude, longitude):
    """Apple Watch runs with a recorded average heart rate. Location is a rough home area."""
    raw = pd.read_csv(path)
    raw = raw[raw["app"].eq("Apple Watch") & ~raw["exact_repeat"]]
    return clean(add_calendar(pd.DataFrame({
        "runner": "personal", "start": pd.to_datetime(raw["start_utc"], utc=True),
        "minutes": raw["duration_minutes"], "pace": raw["pace_min_mile"],
        "average_hr": raw["recorded_average_hr_bpm"], "latitude": latitude, "longitude": longitude})))


def add_calendar(runs):
    """Season and time of day stand in for weather where no weather was collected."""
    day = runs["start"].dt.dayofyear
    hour = (runs["start"].dt.hour + runs["start"].dt.minute / 60 + runs["longitude"] / 15) % 24
    runs["summer"] = np.cos(2 * np.pi * (day - 200) / 365.25) * np.sign(runs["latitude"])
    runs["local_hour_sin"] = np.sin(2 * np.pi * hour / 24)
    runs["local_hour_cos"] = np.cos(2 * np.pi * hour / 24)
    runs["log_minutes"] = np.log(runs["minutes"].where(runs["minutes"] > 0))
    return runs


def design(pace, log_minutes):
    """Inputs for the simple per runner line, centered on typical values."""
    return np.column_stack([np.ones_like(pace), pace - 8.7, log_minutes - np.log(60)])


def runner_lines(runs, target):
    """Mean and spread of the simple line across training runners, and typical run to run noise."""
    lines, noise = [], []
    for _, group in runs.groupby("runner"):
        x, y = design(group["pace"].to_numpy(), group["log_minutes"].to_numpy()), group[target].to_numpy()
        line, *_ = np.linalg.lstsq(x, y, rcond=None)
        lines.append(line)
        noise.append(np.var(y - x @ line, ddof=3))
    lines = np.array(lines)
    spread = np.cov(lines.T) + np.diag([4.0, 0.25, 0.25])
    return lines.mean(axis=0), spread, float(np.mean(noise))


def add_heat_change(rows, i, past, temperature):
    """How much warmer this run is than the runner's own recent runs, a rough heat adaptation signal."""
    recent = temperature[past[-10:]]
    if np.isfinite(recent).any():
        rows["warmer_than_recent"] = temperature[i] - np.nanmean(recent)


def history_table(runs, target, size, prior, start_at=0, half_life=HALF_LIFE_DAYS):
    """One row per run from position start_at, using its last `size` runs as history."""
    mean, spread, noise = prior
    rows = []
    for _, group in runs.groupby("runner", sort=False):
        group = group.sort_values("start")
        days = (group["start"] - group["start"].iloc[0]).dt.total_seconds().to_numpy() / 86400
        ends = days + group["minutes"].to_numpy() / 1440
        pace, log_minutes = group["pace"].to_numpy(), group["log_minutes"].to_numpy()
        minutes, y = group["minutes"].to_numpy(), group[target].to_numpy()
        x = design(pace, log_minutes)
        temperature = group["temperature_c"].to_numpy() if "temperature_c" in group else None
        for i in range(max(start_at, size), len(group)):
            row = {"index": group.index[i], "n_history": size}
            past = np.arange(i - size, i)
            past = past[ends[past] <= days[i]]
            line = mean
            if len(past):
                fresh = 0.5 ** ((days[i] - ends[past]) / half_life)
                weighted = x[past].T * fresh / noise
                line = np.linalg.solve(np.linalg.inv(spread) + weighted @ x[past],
                                       np.linalg.solve(spread, mean) + weighted @ y[past])
                gap = ((pace[past] - pace[i]) / 0.5) ** 2 + ((log_minutes[past] - log_minutes[i]) / 0.35) ** 2
                near = fresh * np.exp(-gap / 2) + 1e-6
                last = past[-5:]
                row |= {"past_hr": fresh @ y[past] / fresh.sum(), "past_pace": pace[past].mean(),
                        "past_log_minutes": log_minutes[past].mean(), "recent_hr": y[last].mean(),
                        "similar_hr": near @ y[past] / near.sum(), "support": near.sum(),
                        "days_since_last": min(days[i] - ends[past[-1]], 60),
                        "minutes_7d": minutes[past][days[past] > days[i] - 7].sum(),
                        "minutes_28d": minutes[past][days[past] > days[i] - 28].sum()}
                if temperature is not None:
                    add_heat_change(row, i, past, temperature)
                row["pace_change"] = pace[i] - row["past_pace"]
                row["minutes_change"] = log_minutes[i] - row["past_log_minutes"]
            row["bayes_hr"] = x[i] @ line
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows).set_index("index")
    table = table.reindex(columns=[*HISTORY, *FORM, "support", "warmer_than_recent"])
    conditions = [c for c in CONDITIONS if c in runs]
    return runs.loc[table.index, ["runner", "start", *PLAN, *CALENDAR, *conditions, target]].join(table)
