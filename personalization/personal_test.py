"""Test the shared model on personal Apple Watch runs that it never trained on.

    python3 -m personalization.personal_test FITREC_TABLE.csv personal_running_log.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .data import CALENDAR, FORM, HISTORY, PLAN, history_table, load_apple, load_fitrec, runner_lines
from .evaluate import MAIN, OUTPUT, training_table
from .models import Personalized, individual_line, learners

TARGET = "average_hr"
SIZES = (0, 5, 10, 25)
SCORE_FROM = 25


def predict_personal(fitrec, own):
    prior = runner_lines(fitrec, TARGET)
    model = Personalized(learners()[MAIN], TARGET, PLAN + CALENDAR + FORM + HISTORY)
    model.fit(training_table(fitrec, TARGET, prior))
    tables = {size: history_table(own, TARGET, size, prior, SCORE_FROM) for size in SIZES}
    return {size: (table, model.predict(table)) for size, table in tables.items()}


def interval(errors, block=4, draws=5000, seed=0):
    n = len(errors)
    starts = np.random.default_rng(seed).integers(0, n, (draws, -(-n // block)))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return [round(float(v), 2) for v in np.percentile(errors[index].mean(axis=1), [2.5, 97.5])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fitrec", type=Path)
    parser.add_argument("personal", type=Path)
    args = parser.parse_args()
    fitrec = load_fitrec(args.fitrec)
    # Rough area only. It sets the season and local hour.
    own = load_apple(args.personal, latitude=29.75, longitude=-82.25)
    report = {"usable_runs": len(own), "scored_runs": len(own) - SCORE_FROM, "mae_bpm": {}}
    for size, (table, predicted) in predict_personal(fitrec, own).items():
        actual = table[TARGET].to_numpy()
        candidates = {"shared model": predicted, "population average":
                      np.full(len(table), fitrec.groupby("runner")[TARGET].mean().mean())}
        if size:
            candidates["own recent average"] = table["past_hr"].to_numpy()
            candidates["own line only"] = individual_line(own, table, TARGET, size)
        for name, values in candidates.items():
            miss = np.abs(values - actual)
            report["mae_bpm"].setdefault(name, {})[str(size)] = {
                "mean": round(float(miss.mean()), 2), "interval_95": interval(miss)}
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "personal_runs.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
