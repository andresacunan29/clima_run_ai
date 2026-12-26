"""Evaluate the v2 model. Writes aggregate numbers only, never individual runs.

Usage from the repository root:
    python -m model_v2.evaluate PATH_TO/processed/expanded --stage development
    python -m model_v2.evaluate PATH_TO/processed/expanded --stage final
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import HISTORY, PLAN, WEATHER, add_features, read_runs
from .model import Blend, compare_errors, interval_width, rolling_folds
from .support import v1_support, v2_support

V1 = ["pace_min_mile", "duration_minutes", "temperature_c", "humidity_percent"]
RECENT = {"drift_bpm": "recent_drift", "late_hr_bpm": "recent_late_hr"}
OUTPUT = Path(__file__).resolve().parent / "evidence"


def load_primary(folder):
    """All workouts, then the main runner's development and held-out runs with features."""
    everything = read_runs(folder / "workout_features.csv")
    primary = read_runs(folder / "candidates_with_weather_v1.csv")
    primary = primary[primary["weather_status"].eq("matched") & primary["review_status"].eq("not_reviewed")]
    primary = add_features(primary, everything)
    held_out = primary["split"].eq("test")
    return everything, primary[~held_out].reset_index(drop=True), primary[held_out].reset_index(drop=True)


def v1_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def candidate_errors(old, new, columns, target):
    """Errors on new runs for the two simple references, the v1 inputs, and the blend."""
    actual = new[target].to_numpy()
    average = old[target].mean()
    errors = {"mean": actual - average,
              "recent_average": actual - new[RECENT[target]].fillna(average).to_numpy(),
              "blend": actual - Blend(columns, target).fit(old).predict(new)}
    if set(V1) <= set(columns):
        errors["v1_inputs"] = actual - v1_model().fit(old[V1], old[target]).predict(new[V1])
    return errors


def rolling(frame, columns, target):
    """Out of sample errors, always training on older runs."""
    folds = [candidate_errors(frame.iloc[old], frame.iloc[new], columns, target)
             for old, new in rolling_folds(len(frame))]
    return {name: np.concatenate([fold[name] for fold in folds]) for name in folds[0]}


def pace_direction(runs, excluded):
    """Change in each target per extra minute per mile, within the same runner and quarter.

    A slower pace is expected to lower heart rate. This checks which target agrees,
    after accounting for run length and for fitness changing between quarters.
    """
    runs = runs[runs["screen_pass"] & runs["drift_bpm"].abs().lt(15) & ~runs["workout_id"].isin(excluded)].copy()
    runs["quarter"] = runs["start_utc"].dt.year * 4 + runs["start_utc"].dt.quarter
    runs["log_duration"] = np.log(runs["duration_minutes"])
    result = {}
    for label, group in runs.groupby("history_label"):
        if len(group) < 60:
            continue
        result[label] = {"runs": len(group)}
        inputs = group[["pace_min_mile", "log_duration"]]
        inputs = (inputs - inputs.groupby(group["quarter"]).transform("mean")).to_numpy()
        for target in HISTORY:
            y = group[target] - group.groupby("quarter")[target].transform("mean")
            slope, *_ = np.linalg.lstsq(inputs, y, rcond=None)
            residual = y - inputs @ slope
            freedom = len(group) - 2 - group["quarter"].nunique()
            error = np.sqrt(np.linalg.inv(inputs.T @ inputs)[0, 0] * (residual @ residual) / freedom)
            result[label][target] = {"bpm_per_min_mile": float(slope[0]),
                                     "interval_95": [float(slope[0] - 1.96 * error), float(slope[0] + 1.96 * error)]}
    return result


def support_report(supported, blend_errors):
    """Coverage of the pace comparison, and blend error inside and outside it."""
    size = np.abs(blend_errors)
    return {"plans": len(supported), "plans_supported": int(supported.sum()),
            "coverage_percent": float(100 * supported.mean()),
            "mae_supported_bpm": float(size[supported].mean()) if supported.any() else None,
            "mae_unsupported_bpm": float(size[~supported].mean()) if (~supported).any() else None}


def summary(errors):
    result = {f"{name}_versus_mean": compare_errors(e, errors["mean"])
              for name, e in errors.items() if name != "mean"}
    result["blend_versus_recent_average"] = compare_errors(errors["blend"], errors["recent_average"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stage", choices=("development", "final"), required=True)
    args = parser.parse_args()
    everything, dev, test = load_primary(args.folder)
    # Runners that played no part in choosing the features or settings. No weather was collected for them.
    others = everything[everything["screen_pass"] & everything["drift_bpm"].abs().lt(15)
                        & everything["runner_id"].ne(dev["runner_id"].iloc[0])]
    others = {label: add_features(group, everything)
              for label, group in others.groupby("history_label") if len(group) >= 200}

    report = {}
    for target in HISTORY:
        columns = PLAN + WEATHER + HISTORY[target]
        errors = rolling(dev, columns, target)
        width = interval_width(errors["blend"])
        section = report[target] = {"development": {"scored_runs": len(errors["mean"]), **summary(errors)}}
        folds = rolling_folds(len(dev))
        for name, rule in (("v1", v1_support), ("v2", v2_support)):
            supported = np.concatenate([rule(dev.iloc[old], dev.iloc[new]) for old, new in folds])
            section["development"][f"support_{name}"] = support_report(supported, errors["blend"])
        no_weather = rolling(dev, PLAN + HISTORY[target], target)["blend"]
        section["development"]["blend_versus_blend_without_weather"] = compare_errors(errors["blend"], no_weather)
        if args.stage == "development":
            continue
        errors = candidate_errors(dev, test, columns, target)
        section["held_out_test"] = {
            "runs": len(test), **summary(errors),
            "interval_80_half_width_bpm": width,
            "interval_80_observed_coverage": float(np.mean(np.abs(errors["blend"]) <= width)),
            # v1 used the training split only as its history, so that count is kept comparable.
            "support_v1": support_report(v1_support(dev[dev["split"] == "training"], test), errors["blend"]),
            "support_v2": support_report(v2_support(dev, test), errors["blend"]),
        }
        no_weather = candidate_errors(dev, test, PLAN + HISTORY[target], target)["blend"]
        section["held_out_test"]["blend_versus_blend_without_weather"] = compare_errors(errors["blend"], no_weather)
        if target == "drift_bpm":
            train = dev[dev["split"] == "training"]
            actual = test[target].to_numpy()
            section["held_out_test"]["v1_as_submitted"] = compare_errors(
                actual - v1_model().fit(train[V1], train[target]).predict(test[V1]),
                actual - train[target].mean())
        section["other_runners_without_weather"] = {}
        for label, group in others.items():
            errors = rolling(group, PLAN + HISTORY[target], target)
            section["other_runners_without_weather"][label] = {
                "scored_runs": len(errors["mean"]), **summary(errors)}

    if args.stage == "final":
        report["pace_direction"] = pace_direction(everything, set(test["workout_id"]))
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / f"{args.stage}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
