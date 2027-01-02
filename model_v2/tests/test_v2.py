"""Checks on made up data. No FitRec records are needed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "clima_run_demo")]

import planner  # noqa: E402
from model_v2.evaluate import V1  # noqa: E402
from model_v2.export import build_bundle  # noqa: E402
from model_v2.features import add_features  # noqa: E402
from model_v2.model import compare_errors, interval_width, rolling_folds  # noqa: E402
from model_v2.support import v2_support  # noqa: E402


@pytest.fixture
def runs():
    rng = np.random.default_rng(1)
    n = 320
    start = pd.Timestamp("2020-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 2, unit="D")
    duration = rng.uniform(45, 100, n)
    pace = rng.uniform(8, 10, n)
    return pd.DataFrame({
        "workout_id": range(n), "runner_id": 1, "start_utc": start,
        "end_utc": start + pd.to_timedelta(duration, unit="min"), "duration_minutes": duration,
        "pace_min_mile": pace, "temperature_c": rng.uniform(0, 30, n), "humidity_percent": rng.uniform(30, 90, n),
        "drift_bpm": rng.normal(1.5, 2, n), "late_hr_bpm": 220 - 8 * pace + rng.normal(0, 2, n), "screen_pass": True})


def test_history_ignores_the_run_itself_and_later_runs(runs):
    before = add_features(runs, runs)
    changed = runs.copy()
    changed.loc[100:, ["drift_bpm", "late_hr_bpm", "pace_min_mile", "duration_minutes"]] = 12
    columns = ["recent_drift", "recent_late_hr", "usual_pace", "usual_duration"]
    after = add_features(changed, changed)
    pd.testing.assert_frame_equal(before.loc[:100, columns], after.loc[:100, columns])
    assert not np.allclose(before.loc[110, columns].astype(float), after.loc[110, columns].astype(float))
    assert before.loc[0, columns].isna().all()


def test_folds_always_train_on_older_runs():
    for old, new in rolling_folds(320):
        assert old.max() < new.min()


def test_interval_and_error_comparison():
    assert interval_width(np.arange(1, 100), 0.80) == 80
    result = compare_errors(np.ones(50), np.full(50, 2.0))
    assert result["improvement_percent"] == 50 and result["interval_95_percent"] == [50, 50]


def test_exported_planner_matches_training_code(runs):
    data = add_features(runs, runs)
    dev, test = data.iloc[:260].reset_index(drop=True), data.iloc[260:].reset_index(drop=True)
    bundle = build_bundle(dev, test)
    supported = v2_support(dev, test)
    assert 0 < supported.sum() < len(test)
    for plan, expected in zip(test[V1].to_numpy().tolist(), supported, strict=True):
        result, options = planner.compare(bundle, plan)
        assert (result == "compared") == expected
        if expected:
            assert options[1]["late_hr"] < options[0]["late_hr"]
        else:
            assert options[0]["late_hr"] is None and options[1]["margin"] is None
