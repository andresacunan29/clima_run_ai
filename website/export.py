"""Fit the small model that the website runs in the browser.

    python3 -m website.export data/processed/all_runners.csv.gz     writes website/model.js, which Git ignores
    python3 -m website.export --demo                                writes website/demo_model.js from made up runners

The real model uses the development runners only. Keep website/model.js off GitHub.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from personalization.curve import STEPS
from personalization.data import HISTORY, PLAN, add_calendar, load_all_runners, runner_lines, split_runners
from personalization.evaluate import SCORE_FROM, fold_of, tables
from personalization.models import Personalized

FOLDER = Path(__file__).resolve().parent
TARGET = "average_hr"
INPUTS = PLAN + HISTORY
LENGTHS = [25, 35, 45, 60, 75, 90, 120]  # minutes at which the typical shape is stored
SIMILAR = [0.5, 1, 2, 4]  # cut points for how many recent runs look like the plan


def typical_shape(runs):
    """Average heart rate above or below the run's mean in each 5 minute step, by run length."""
    gap = runs[STEPS].sub(runs[TARGET], axis=0)
    share = 1 / runs.groupby("runner")["minutes"].transform("size") ** 0.5
    rows = []
    for length in LENGTHS:
        near = share * np.exp(-((np.log(runs["minutes"]) - np.log(length)) / 0.12) ** 2 / 2)
        total = gap.notna().mul(near, axis=0).sum().clip(lower=1e-9)
        shape = (gap.fillna(0).mul(near, axis=0).sum() / total).to_numpy().copy()
        last = int(np.ceil(length / 5))
        shape[last:] = shape[last - 1]
        rows.append(np.round(shape, 2).tolist())
    return rows


def fit(runs):
    prior = runner_lines(runs, TARGET)
    rows = pd.concat(tables(runs, TARGET, prior).values())
    learner = make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler(), Ridge(10))
    return prior, Personalized(learner, TARGET, INPUTS).fit(rows)


def misses(runs, start_at):
    """Errors on runners left out of the fit."""
    fold, parts = fold_of(runs), []
    for number in range(4):
        prior, model = fit(runs[fold != number])
        for size, table in tables(runs[fold == number], TARGET, prior, start_at).items():
            if len(table):
                parts.append(pd.DataFrame({"runner": table["runner"], "size": size, "support": table["support"].fillna(0),
                                           "miss": np.abs(model.predict(table) - table[TARGET])}))
    return pd.concat(parts)


def spread(part, level=0.80):
    """Average miss and the 80% point, counting each runner once."""
    order = np.argsort(part["miss"].to_numpy())
    weight = (1 / part.groupby("runner")["miss"].transform("size")).to_numpy()[order]
    half = part["miss"].to_numpy()[order][np.searchsorted(np.cumsum(weight) / weight.sum(), level)]
    return {"half": round(float(half), 2), "mae": round(float(part.groupby("runner")["miss"].mean().mean()), 2)}


def export(runs, start_at=SCORE_FROM):
    missed = misses(runs, start_at)
    known = missed[missed["size"] >= 5]
    band = np.digitize(known["support"], SIMILAR)
    prior, model = fit(runs)
    _, scaler, ridge = model.learner.named_steps.values()
    return {"inputs": INPUTS, "mean": prior[0].tolist(), "spread": prior[1].tolist(), "noise": prior[2],
            "center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "coef": ridge.coef_.tolist(),
            "intercept": float(ridge.intercept_), "dev": {"0": spread(missed[missed["size"] == 0])},
            "bands": [{"upto": top, **spread(known[band == i])} for i, top in enumerate([*SIMILAR, None])],
            "anchors": LENGTHS, "shape": typical_shape(runs)}


def made_up_runs(runners=80, each=140, seed=7):
    """Invented runners for the public demo. No value here comes from a real person."""
    rng, parts = np.random.default_rng(seed), []
    for number in range(runners):
        level, slope, longer = rng.normal(150, 11), rng.normal(-7, 2.5), rng.normal(3, 3)
        pace = rng.normal(rng.normal(9.3, 1), 0.7, each).clip(5, 14.5)
        minutes = np.exp(rng.normal(np.log(48), 0.35, each)).clip(21, 130)
        days = np.cumsum(rng.choice([1, 2, 3, 4], each))
        heart = level + slope * (pace - 9.3) + longer * np.log(minutes / 48) + rng.normal(0, 6, each)
        runs = pd.DataFrame({"runner": f"demo{number:03d}", "start": pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(days, "D"),
                             "minutes": minutes, "pace": pace, TARGET: heart.clip(85, 205), "latitude": 29.7, "longitude": -82.3})
        middle = np.arange(len(STEPS)) * 5 + 2.5
        rise = 2 - 16 * np.exp(-middle / 6)
        curve = runs[TARGET].to_numpy()[:, None] + rise + rng.normal(0, 2, (each, len(STEPS)))
        curve[middle[None, :] - 2.5 >= minutes[:, None]] = np.nan
        parts.append(runs.join(pd.DataFrame(curve, columns=STEPS)))
    return add_calendar(pd.concat(parts, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if not args.demo and not args.source:
        parser.error("give the runner table or use --demo")
    model = export(made_up_runs()) if args.demo else export(split_runners(load_all_runners(args.source))[0])
    path = FOLDER / ("demo_model.js" if args.demo else "model.js")
    path.write_text("window.CLIMA_MODEL=" + json.dumps({**model, "demo": args.demo}, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
