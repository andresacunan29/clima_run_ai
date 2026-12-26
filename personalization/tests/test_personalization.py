"""Checks on made up runners. No private data is needed."""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from personalization import extract_fitrec  # noqa: E402
from personalization.curve import STEPS, past_shape  # noqa: E402
from personalization.data import (CONDITIONS, DESIGN_RUNNERS, add_calendar, clean, history_table,  # noqa: E402
                                  runner_lines, second_accounts, split_runners)
from personalization.deep import sequences  # noqa: E402
from personalization.evaluate import MAIN, TREES, score  # noqa: E402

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
            "minutes": minutes, "pace": pace, "latitude": 40.0, "longitude": 0.0, "climb": 5.0,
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


def test_history_helps_a_new_runner(runs):
    new = runs["runner"] == "p4"
    scored = score(runs[~new], runs[new], TARGET, main_only=True)
    miss = (scored["predicted"] - scored["actual"]).abs().groupby([scored["model"], scored["size"]]).mean()
    for model in (MAIN, TREES):
        assert miss[model, 10] < 0.5 * miss[model, 0]
    assert scored.groupby("size")["run"].nunique().eq(60).all()


def test_sequence_and_curve_inputs_ignore_later_runs(runs):
    runs = runs.assign(**{name: runs[TARGET] + 0.3 * i for i, name in enumerate(STEPS)})
    prior = runner_lines(runs, TARGET)
    table = history_table(runs, TARGET, 10, prior)
    position = runs.groupby("runner").cumcount()
    changed = runs.copy()
    changed.loc[position >= 60, [TARGET, *STEPS]] *= 1.2
    early = table[position.loc[table.index] < 60]
    for before, after in zip(sequences(runs, early, TARGET), sequences(changed, early, TARGET)):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(past_shape(runs, early)[0], past_shape(changed, early)[0])


def test_locked_runners_are_whole_and_fixed():
    names = [f"r{i:04d}" for i in range(850)]
    runs = pd.DataFrame({"runner": np.repeat(names, 3)})
    dev, locked = split_runners(runs)
    assert not set(dev["runner"]) & set(locked["runner"])
    assert set(DESIGN_RUNNERS) <= set(dev["runner"])
    assert set(split_runners(runs.sample(frac=1, random_state=1))[1]["runner"]) == set(locked["runner"])


def test_smaller_copy_of_an_account_is_found():
    raw = pd.DataFrame({"runner": ["a"] * 8 + ["b"] * 6 + ["c"] * 8, "start_unix": [*range(8), *range(6), *range(100, 108)],
                        "minutes": 40.0})
    assert second_accounts(raw) == {"b"}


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
