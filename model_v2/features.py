"""Features a runner could know before leaving. History uses finished runs only."""
import numpy as np
import pandas as pd

PLAN = ["pace_min_mile", "duration_minutes", "log_duration"]
WEATHER = ["temperature_c", "humidity_percent", "heat_above_15c"]
HISTORY = {
    "drift_bpm": ["recent_drift", "duration_ratio", "relative_pace"],
    "late_hr_bpm": ["recent_late_hr", "duration_ratio", "relative_pace"],
}
HALF_LIFE_DAYS = 30
RECENT_RUNS = 10


def read_runs(path):
    runs = pd.read_csv(path)
    for column in ("start_utc", "end_utc"):
        runs[column] = pd.to_datetime(runs[column], utc=True)
    return runs


def add_features(targets, all_runs):
    """Return targets sorted by start, with features from runs that ended earlier.

    all_runs holds every recorded workout. Drift and pace history come from runs
    that passed the quality screen. Typical duration uses any run of 40+ minutes.
    """
    targets = targets.sort_values("start_utc").reset_index(drop=True)
    history = all_runs[all_runs["end_utc"].notna()].sort_values("end_utc")
    rows = []
    for run in targets.itertuples():
        past = history[(history["runner_id"] == run.runner_id)
                       & (history["end_utc"] < run.start_utc)]
        # Same 15 bpm limit everywhere: larger values were sensor problems in review.
        good = past[past["screen_pass"] & past["drift_bpm"].abs().lt(15)]
        long_runs = past[past["duration_minutes"] >= 40]
        age = (run.start_utc - good["end_utc"]).dt.total_seconds() / 86400
        weight = 0.5 ** (age / HALF_LIFE_DAYS)
        total = weight.sum()
        rows.append({
            "recent_drift": (weight * good["drift_bpm"]).sum() / total if total > 0 else np.nan,
            "recent_late_hr": (weight * good["late_hr_bpm"]).sum() / total if total > 0 else np.nan,
            "usual_pace": good["pace_min_mile"].tail(RECENT_RUNS).mean(),
            "usual_duration": long_runs["duration_minutes"].tail(RECENT_RUNS).mean(),
        })
    out = targets.join(pd.DataFrame(rows, index=targets.index))
    out["log_duration"] = np.log(out["duration_minutes"])
    out["duration_ratio"] = out["duration_minutes"] / out["usual_duration"]
    out["relative_pace"] = out["pace_min_mile"] - out["usual_pace"]
    if "temperature_c" in out:
        out["heat_above_15c"] = (out["temperature_c"] - 15).clip(lower=0)
    return out
