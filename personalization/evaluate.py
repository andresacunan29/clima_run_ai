"""How well does a model trained on many runners predict someone it has never seen?

    python3 -m personalization.evaluate ALL_RUNNERS.csv.gz --stage development
    python3 -m personalization.evaluate ALL_RUNNERS.csv.gz --stage final --weather WEATHER.pkl

Development uses four groups of runners. Final trains on every development runner and
scores the locked ones. Only totals are written to personalization/evidence/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .curve import CURVE_SIZES, CurveModel, long_table
from .data import (CALENDAR, CONDITIONS, FORM, HISTORY, HISTORY_SIZES, PLAN, ROUTE, WEATHER, history_table,
                   load_all_runners, runner_lines, split_runners)
from .deep import SequenceModel
from .models import INPUTS, Personalized, individual_line, learners

MAIN = "attention"  # chosen on development runners, where averaging it with xgboost added nothing
TREES = "xgboost"  # used alone where one part of the study is switched on or off
MAIN_INPUTS = INPUTS + ROUTE
SCORE_FROM = 100  # score each runner from run 101 on, so every history size is judged on the same runs
FEATURE_STEPS = {
    "plan and past heart rate": PLAN + HISTORY,
    "plus training load": PLAN + HISTORY + FORM,
    "plus season and time of day": PLAN + HISTORY + FORM + CALENDAR,
    "plus hills": PLAN + HISTORY + FORM + CALENDAR + ROUTE,
}
RUNNER_COUNTS = (10, 50, 200)
OUTPUT = Path(__file__).resolve().parent / "evidence"


def in_parallel(function, runs, *rest):
    """Split by runner so each process keeps whole histories."""
    groups = np.array_split(runs["runner"].unique(), 8)
    parts = Parallel(4)(delayed(function)(runs[runs["runner"].isin(g)], *rest) for g in groups if len(g))
    return pd.concat([part for part in parts if len(part)])


def tables(runs, target, prior, start_at=0):
    return {size: in_parallel(history_table, runs, target, size, prior, start_at) for size in HISTORY_SIZES}


def fit_trees(rows, target, inputs=MAIN_INPUTS):
    learner = learners()[TREES]
    learner.set_params(n_jobs=4)
    return Personalized(learner, target, inputs).fit(rows)


def fit_main(runs, target, prior):
    return SequenceModel(MAIN, target).fit(runs, pd.concat(tables(runs, target, prior).values()))


def score(train, test, target, main_only=False):
    """Predictions for unseen runners, one row per run, history size and model."""
    prior = runner_lines(train, target)
    rows = pd.concat(tables(train, target, prior).values())
    scored = tables(test, target, prior, SCORE_FROM)
    trees = {TREES: fit_trees(rows, target)}
    sequence = {MAIN: SequenceModel(MAIN, target).fit(train, rows)}
    fewer = {}
    if not main_only:
        sequence["gru"] = SequenceModel("gru", target).fit(train, rows)
        for label, learner in learners().items():
            if label != TREES:
                trees[label] = Personalized(learner, target, MAIN_INPUTS).fit(rows)
        for label, inputs in FEATURE_STEPS.items():
            trees[label] = fit_trees(rows, target, inputs)
        shuffled = np.random.default_rng(0).permutation(np.sort(train["runner"].unique()))
        for count in RUNNER_COUNTS:
            few = train[train["runner"].isin(shuffled[:count])]
            own_prior = runner_lines(few, target)
            few_rows = pd.concat(tables(few, target, own_prior).values())
            fewer[f"xgboost trained on {count} runners"] = (
                fit_trees(few_rows, target), tables(test, target, own_prior, SCORE_FROM))
    average = train.groupby("runner")[target].mean().mean()
    results = []
    for size, table in scored.items():
        guesses = {"population average": np.full(len(table), average),
                   "shrunken personal line": table["bayes_hr"].to_numpy()}
        if size:
            guesses["own recent average"] = table["past_hr"].to_numpy()
            guesses["own line only"] = individual_line(test, table, target, size)
        guesses |= {label: model.predict(table) for label, model in trees.items()}
        guesses |= {label: model.predict(test, table) for label, model in sequence.items()}
        guesses |= {label: model.predict(own[size].loc[table.index]) for label, (model, own) in fewer.items()}
        for label, guess in guesses.items():
            results.append(pd.DataFrame({
                "runner": table["runner"].to_numpy(), "run": table.index, "size": size, "model": label,
                "actual": table[target].to_numpy(), "predicted": guess,
                "support": table["support"].fillna(0).to_numpy()}))
    return pd.concat(results, ignore_index=True)


def fold_of(runs, folds=4):
    names = np.random.default_rng(0).permutation(np.sort(runs["runner"].unique()))
    return runs["runner"].map({name: i % folds for i, name in enumerate(names)})


def out_of_fold(runs, target, **options):
    fold = fold_of(runs)
    return pd.concat([score(runs[fold != f], runs[fold == f], target, **options) for f in range(4)], ignore_index=True)


def per_runner(predictions):
    error = (predictions["predicted"] - predictions["actual"]).abs()
    return error.groupby([predictions["model"], predictions["size"], predictions["runner"]]).mean().unstack()


def over_runners(values, draws=5000, seed=0):
    """Average over runners, each counted once, with a bootstrap that resamples runners."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    picks = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return {"mean": round(float(values.mean()), 3), "interval_95": [round(float(low), 3), round(float(high), 3)]}


def summarize(predictions):
    table = per_runner(predictions)
    report = {"runners": int(predictions["runner"].nunique()), "runs": int(predictions["run"].nunique()), "mae_bpm": {}}
    for (label, size), values in table.iterrows():
        report["mae_bpm"].setdefault(label, {})[str(size)] = over_runners(values)
    best = table.loc[MAIN]
    sizes = [s for s in HISTORY_SIZES if s]
    report["bpm_saved_vs_own_line"] = {
        str(s): over_runners(table.loc[("own line only", s)] - best.loc[s]) for s in sizes}
    report["share_of_runners_better_than_own_line"] = {
        str(s): round(float((table.loc[("own line only", s)] > best.loc[s]).mean()), 3) for s in sizes}
    report["bpm_saved_vs_xgboost_alone"] = {
        str(s): over_runners(table.loc[(TREES, s)] - best.loc[s]) for s in HISTORY_SIZES}
    report["bpm_saved_by_more_history"] = {
        f"{a} to {b}": over_runners(best.loc[a] - best.loc[b]) for a, b in zip(HISTORY_SIZES, HISTORY_SIZES[1:])}
    return report


def ranges(calibration, predictions, level=0.80):
    """Range width comes from development runners. Coverage is checked on the locked ones."""
    report = {}
    for size in HISTORY_SIZES:
        known, new = (p[(p["model"] == MAIN) & (p["size"] == size)] for p in (calibration, predictions))
        misses = (known["predicted"] - known["actual"]).abs()
        # Give each runner the same total weight before reading off the 80% point.
        weight = 1 / known.groupby("runner")["run"].transform("size")
        order = np.argsort(misses.to_numpy())
        reached = np.cumsum(weight.to_numpy()[order]) / weight.sum()
        width = float(misses.to_numpy()[order][np.searchsorted(reached, level)])
        inside = ((new["predicted"] - new["actual"]).abs() <= width).groupby(new["runner"]).mean()
        report[str(size)] = {"half_width_bpm": round(width, 2), "coverage": over_runners(inside),
                             "runners_below_60_percent": round(float((inside < 0.6).mean()), 3)}
    return report


def refusal(predictions, size=25):
    """Error when answering only the plans with the most similar past runs."""
    main = predictions[(predictions["model"] == MAIN) & (predictions["size"] == size)].copy()
    main["miss"] = (main["predicted"] - main["actual"]).abs()
    main["rank"] = main.groupby("runner")["support"].rank(pct=True, ascending=False)
    return {f"{share}%": over_runners(main[main["rank"] <= share / 100].groupby("runner")["miss"].mean())
            for share in (100, 80, 60, 40, 20)}


def curves(train, test):
    """Heart rate in 5 minute steps against two simple alternatives."""
    prior = runner_lines(train, "average_hr")
    level = fit_trees(pd.concat(tables(train, "average_hr", prior).values()), "average_hr")
    model = CurveModel().fit(pd.concat([in_parallel(long_table, train, prior, size) for size in CURVE_SIZES]))
    report = {}
    for size in CURVE_SIZES:
        long = in_parallel(long_table, test, prior, size, SCORE_FROM)
        flat = level.predict(long)
        guesses = {"curve model": model.predict(long), "flat line at predicted average": flat,
                   "predicted average plus own usual shape": flat + long["past_shape"].to_numpy()}
        report[str(size)] = {}
        for name, guess in guesses.items():
            miss = pd.Series(np.abs(guess - long["actual"].to_numpy())).groupby(
                [long["runner"].to_numpy(), long["run"].to_numpy()]).mean().groupby(level=0).mean()
            report[str(size)][name] = over_runners(miss)
    return report


def weather_test(train, test, target="average_hr"):
    """Same runs, same model, with and without recorded weather."""
    prior = runner_lines(train, target)
    with_weather = lambda t: t[t["temperature_c"].notna()]  # noqa: E731
    rows = with_weather(pd.concat(tables(train, target, prior).values()))
    fitted = {label: fit_trees(rows, target, inputs)
              for label, inputs in (("without", MAIN_INPUTS), ("with", MAIN_INPUTS + WEATHER))}
    report = {}
    for size, table in tables(test, target, prior, SCORE_FROM).items():
        table = with_weather(table)
        for name, part in (("all", table), ("20C or warmer", table[table["temperature_c"] >= 20])):
            miss = {k: pd.Series(np.abs(m.predict(part) - part[target].to_numpy())).groupby(
                part["runner"].to_numpy()).mean() for k, m in fitted.items()}
            report.setdefault(name, {})[str(size)] = {
                "runners": int(part["runner"].nunique()), "runs": len(part), "without": over_runners(miss["without"]),
                "bpm_saved_by_weather": over_runners(miss["without"] - miss["with"])}
    return report


def pace_direction(runs):
    """Within each runner and quarter, does a slower pace go with a lower heart rate?"""
    slopes = []
    for _, group in runs.groupby("runner"):
        quarter = group["start"].dt.year * 4 + group["start"].dt.quarter
        columns = group[["pace", "log_minutes", "average_hr"]]
        centered = (columns - columns.groupby(quarter).transform("mean")).to_numpy()
        if len(group) >= 50 and centered[:, 0].std() > 0.1:
            slopes.append(np.linalg.lstsq(centered[:, :2], centered[:, 2], rcond=None)[0][0])
    slopes = np.array(slopes)
    return {"runners": len(slopes), "share_lower_heart_rate_when_slower": round(float((slopes < 0).mean()), 3),
            "median_bpm_per_min_mile": round(float(np.median(slopes)), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--stage", choices=("development", "final"), required=True)
    parser.add_argument("--weather", type=Path, help="Pickle with runner, start and weather columns")
    parser.add_argument("--part", choices=("main", "late", "curve", "weather"), default="main")
    args = parser.parse_args()
    runs = load_all_runners(args.source)
    if args.weather:
        weather = pd.read_pickle(args.weather)[["runner", "start", *CONDITIONS]]
        runs = runs.merge(weather, on=["runner", "start"], how="left", validate="one_to_one")
    dev, locked = split_runners(runs)
    final = args.stage == "final"
    if not final:
        fold = fold_of(dev)
        train, test = dev[fold != 0], dev[fold == 0]
    else:
        train, test = dev, locked
    if args.part == "curve":
        report = curves(train, test)
    elif args.part == "weather":
        report = weather_test(train, test)
    else:
        target = "late_hr" if args.part == "late" else "average_hr"
        if final:
            predictions = score(train, test, target, main_only=args.part == "late")
            report = summarize(predictions)
            report["range_80"] = ranges(out_of_fold(dev, target, main_only=True), predictions)
            report["error_when_answering_only_familiar_plans"] = refusal(predictions)
            if args.part == "main":
                report["pace_direction"] = pace_direction(locked)
        else:
            report = summarize(out_of_fold(dev, target, main_only=True))
    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{args.stage}_{args.part}.json"
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
