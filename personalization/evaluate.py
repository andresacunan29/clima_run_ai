"""Leave one runner out: how well does a shared model predict someone it has never seen?

    python3 -m personalization.evaluate data/processed/expanded/workout_features.csv --weather data/weather_cache_v2

Only group totals are written to personalization/evidence/.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .data import (CALENDAR, FORM, HISTORY, HISTORY_SIZES, PLAN, WEATHER, history_table, load_fitrec, runner_lines)
from .models import Personalized, individual_line, learners

MAIN = "xgboost"
SCORE_FROM = 100  # score each runner from run 101 on, so every history size is judged on the same runs
FEATURE_STEPS = {
    "plan and past heart rate": PLAN + HISTORY,
    "plus training load": PLAN + HISTORY + FORM,
    "plus season and time of day": PLAN + HISTORY + FORM + CALENDAR,
    "plus weather": PLAN + HISTORY + FORM + CALENDAR + WEATHER,
}
OUTPUT = Path(__file__).resolve().parent / "evidence"


def training_table(runs, target, prior):
    return pd.concat([history_table(runs, target, size, prior) for size in HISTORY_SIZES])


def score_runner(runs, target, name, everything=True):
    """Predictions for one runner from models fitted only on the other runners."""
    others, own = runs[runs["runner"] != name], runs[runs["runner"] == name]
    prior = runner_lines(others, target)
    train = training_table(others, target, prior)
    tables = {size: history_table(own, target, size, prior, SCORE_FROM) for size in HISTORY_SIZES}
    results = []

    def record(size, label, predicted):
        table = tables[size]
        results.append(pd.DataFrame({
            "runner": name, "run": table.index, "size": size, "model": label, "actual": table[target],
            "predicted": predicted, "support": table["support"].fillna(0)}))

    names = learners() if everything else {MAIN: learners()[MAIN]}
    fitted = {label: Personalized(model, target).fit(train) for label, model in names.items()}
    if "temperature_c" in runs:
        for label, inputs in FEATURE_STEPS.items():
            fitted[label] = Personalized(learners()[MAIN], target, inputs).fit(train)
    for size, table in tables.items():
        record(size, "population average", others.groupby("runner")[target].mean().mean())
        record(size, "shrunken personal line", table["bayes_hr"].to_numpy())
        if size:
            record(size, "own recent average", table["past_hr"].to_numpy())
            record(size, "own line only", individual_line(own, table, target, size))
        for label, model in fitted.items():
            record(size, label, model.predict(table))
    return pd.concat(results)


def per_runner(predictions):
    error = (predictions["predicted"] - predictions["actual"]).abs()
    return error.groupby([predictions["model"], predictions["size"], predictions["runner"]]).mean().unstack()


def over_runners(values, draws=5000, seed=0):
    """Average over runners, each counted once, with a bootstrap that resamples runners."""
    values = np.asarray(values, float)
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return {"mean": round(float(values.mean()), 3), "interval_95": [round(float(low), 3), round(float(high), 3)]}


def intervals(predictions, level=0.80):
    """Range width for each runner comes from the errors of the other runners."""
    rows = []
    main = predictions[predictions["model"] == MAIN]
    for size, group in main.groupby("size"):
        miss = (group["predicted"] - group["actual"]).abs()
        for name in group["runner"].unique():
            mine = group["runner"] == name
            # Weight runners equally so one person with many runs does not set the width.
            others = miss[~mine].groupby(group["runner"][~mine]).quantile(level).mean()
            rows.append({"size": size, "runner": name, "half_width": others, "covered": (miss[mine] <= others).mean()})
    return pd.DataFrame(rows)


def refusal(predictions, size=25):
    """Error when answering only the plans with the most similar past runs."""
    main = predictions[(predictions["model"] == MAIN) & (predictions["size"] == size)].copy()
    main["miss"] = (main["predicted"] - main["actual"]).abs()
    main["rank"] = main.groupby("runner")["support"].rank(pct=True, ascending=False)
    return {f"{share}%": over_runners(main[main["rank"] <= share / 100].groupby("runner")["miss"].mean())
            for share in (100, 80, 60, 40, 20)}


def study(runs, target, jobs, everything=True):
    counts = runs.groupby("runner").size()
    scored = counts.index[counts >= SCORE_FROM + 50]
    predictions = pd.concat(Parallel(jobs)(delayed(score_runner)(runs, target, name, everything) for name in scored))
    table = per_runner(predictions)
    report = {"training_runners": int(len(counts)), "scored_runners": len(scored),
              "scored_runs": int(predictions["run"].nunique()), "mae_bpm": {}}
    for (label, size), values in table.iterrows():
        report["mae_bpm"].setdefault(label, {})[str(size)] = over_runners(values.dropna())
    best = table.loc[MAIN]
    report["bpm_saved_by_shared_model_vs_own_line"] = {
        str(size): over_runners(table.loc[("own line only", size)] - best.loc[size]) for size in HISTORY_SIZES if size}
    report["bpm_saved_by_more_history"] = {
        f"{a} to {b}": over_runners(best.loc[a] - best.loc[b]) for a, b in zip(HISTORY_SIZES, HISTORY_SIZES[1:])}
    if "plus weather" in table.index.get_level_values(0):
        report["bpm_saved_by_weather"] = {str(size): over_runners(
            table.loc[("plus season and time of day", size)] - table.loc[("plus weather", size)])
            for size in HISTORY_SIZES}
    ranges = intervals(predictions)
    report["range_80"] = {str(size): {"half_width_bpm": round(float(g["half_width"].mean()), 2),
                                      "coverage": over_runners(g["covered"]),
                                      "lowest_runner_coverage": round(float(g["covered"].min()), 3)}
                          for size, g in ranges.groupby("size")}
    report["error_when_answering_only_familiar_plans"] = refusal(predictions)
    return report, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--weather", type=Path, help="Folder for cached Open-Meteo replies")
    parser.add_argument("--name", default="ten_runners")
    parser.add_argument("--jobs", type=int, default=-1)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=UserWarning)
    runs = load_fitrec(args.source)
    if args.weather:
        from .weather import add_weather
        runs = add_weather(runs, args.weather, progress=True)
    report = {target: study(runs, target, args.jobs)[0] for target in ("average_hr", "late_hr")}
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{args.name}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
