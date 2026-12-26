"""Checks on made up runners. No private data is needed."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from personalization import extract_fitrec  # noqa: E402
from personalization.data import CONDITIONS, add_calendar, clean, history_table, runner_lines  # noqa: E402
from personalization.evaluate import score_runner  # noqa: E402

TARGET = "average_hr"


@pytest.fixture(scope="module")
def runs():
    rng = np.random.default_rng(0)
    people = []
    for number in range(5):
        n = 160
        pace, minutes = rng.uniform(7.5, 10, n), rng.uniform(30, 100, n)
        people.append(pd.DataFrame({
            "runner": f"p{number}", "start": pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 2, "D"),
            "minutes": minutes, "pace": pace, "latitude": 40.0, "longitude": 0.0,
            "average_hr": 130 + 8 * number - 7 * (pace - 8.7) + rng.normal(0, 3, n),
            **{name: rng.uniform(5, 25, n) for name in CONDITIONS}}))
    return clean(add_calendar(pd.concat(people, ignore_index=True)))


def test_history_never_sees_the_scored_run_or_later_ones(runs):
    prior = runner_lines(runs, TARGET)
    before = history_table(runs, TARGET, 10, prior)
    changed = runs.copy()
    late = changed.groupby("runner").cumcount() >= 60
    changed.loc[late, TARGET] += 40
    after = history_table(changed, TARGET, 10, prior)
    position = runs.groupby("runner").cumcount().loc[before.index]
    columns = ["past_hr", "recent_hr", "similar_hr", "bayes_hr"]
    pd.testing.assert_frame_equal(before.loc[position <= 60, columns], after.loc[position <= 60, columns])
    assert not np.allclose(before.loc[position == 61, columns], after.loc[position == 61, columns])


def test_history_never_mixes_runners(runs):
    prior = runner_lines(runs, TARGET)
    alone = history_table(runs[runs["runner"] == "p2"], TARGET, 25, prior)
    together = history_table(runs, TARGET, 25, prior)
    pd.testing.assert_frame_equal(alone, together.loc[alone.index])


def test_held_out_runner_does_not_affect_training(runs):
    changed = runs.copy()
    changed.loc[changed["runner"] == "p4", TARGET] = 190
    pick = lambda r: r[(r["size"] == 0) & (r["model"] == "xgboost")]["predicted"].to_numpy()  # noqa: E731
    np.testing.assert_allclose(pick(score_runner(runs, TARGET, "p4", False)),
                               pick(score_runner(changed, TARGET, "p4", False)))


def test_history_helps_a_new_runner(runs):
    scored = score_runner(runs, TARGET, "p4", False)
    main = scored[scored["model"] == "xgboost"]
    miss = (main["predicted"] - main["actual"]).abs().groupby(main["size"]).mean()
    assert miss[10] < 0.5 * miss[0]
    assert {"plus weather", "own line only"} <= set(scored["model"])


def test_fitrec_extraction(tmp_path):
    n = 361
    record = {"sport": "run", "userId": 987654, "gender": "x", "id": 1, "timestamp": [1400000000 + 10 * i for i in range(n)],
              "heart_rate": [120 if i < 210 else 150 for i in range(n)], "altitude": [10.0] * n,
              "latitude": [40 + i * 0.00025 for i in range(n)], "longitude": [5.0] * n}
    source, output = tmp_path / "in.gz", tmp_path / "out.csv.gz"
    with gzip.open(source, "wt") as file:
        file.write(f"{record}\n{record | {'sport': 'bike'}}\nnot a record 'run'\n")
    extract_fitrec.main(str(source), str(output))
    row = pd.read_csv(output)
    assert len(row) == 1 and "987654" not in gzip.open(output, "rt").read()
    assert row.loc[0, ["first_half_hr", "second_half_hr", "hr_0", "hr_40"]].tolist() == [120, 150, 120, 150]
    assert row.loc[0, "pace_min_mile"] == pytest.approx(1609.344 / (0.00025 * 6 * np.pi / 180 * 6371000), rel=1e-3)
