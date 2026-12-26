"""Predict heart rate through a planned run in 5 minute steps."""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .data import ROUTE, history_table
from .models import INPUTS

STEP = 5
LAST_MINUTE = 120
CURVE_SIZES = (0, 5, 25)
STEPS = [f"hr_{m}" for m in range(0, LAST_MINUTE, STEP)]
EXTRA = ["minute", "share_done", "past_shape", "past_shape_runs"]


def past_shape(runs, table):
    """How far above or below average the runner's own past heart rate sat at each step."""
    shape = np.zeros((len(table), len(STEPS)))
    count = np.zeros_like(shape)
    names = table["runner"].to_numpy()
    for name, own in runs[runs["runner"].isin(names)].groupby("runner"):
        own = own.sort_values("start")
        position = {index: i for i, index in enumerate(own.index)}
        gap = own[STEPS].to_numpy() - own["average_hr"].to_numpy()[:, None]
        start = own["start"]
        end = start + pd.to_timedelta(own["minutes"], unit="min")
        end, start = end.to_numpy(), start.to_numpy()
        for row in np.flatnonzero(names == name):
            i = position[table.index[row]]
            past = np.arange(i - int(table["n_history"].iloc[row]), i)
            past = past[end[past] <= start[i]]
            seen = np.isfinite(gap[past])
            count[row] = seen.sum(axis=0)
            # The 3 extra zeros keep one odd run from setting the shape.
            shape[row] = np.where(seen, gap[past], 0).sum(axis=0) / (count[row] + 3)
    return shape, count


def long_table(runs, prior, size, start_at=0):
    """One row per run and 5 minute step."""
    table = history_table(runs, "average_hr", size, prior, start_at)
    if table.empty:
        return table
    shape, count = past_shape(runs, table)
    actual = runs.loc[table.index, STEPS].to_numpy()
    minutes = runs.loc[table.index, "minutes"].to_numpy()
    row, step = np.nonzero(np.isfinite(actual))
    long = table.iloc[row].copy()
    long["run"] = long.index
    long["minute"] = step * STEP + STEP / 2
    long["share_done"] = long["minute"].to_numpy() / minutes[row]
    long["past_shape"], long["past_shape_runs"] = shape[row, step], count[row, step]
    long["actual"] = actual[row, step]
    return long.reset_index(drop=True)


class CurveModel:
    inputs = INPUTS + ROUTE + EXTRA

    def __init__(self, seed=0):
        self.model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, min_child_weight=200, subsample=0.7,
                                  colsample_bytree=0.6, reg_lambda=20, random_state=seed)

    def features(self, long):
        x = long[self.inputs].astype(np.float32).copy()
        for name in ("past_hr", "recent_hr", "similar_hr"):
            x[name] -= long["bayes_hr"]
        return x

    def fit(self, long):
        # Every run counts the same, whether it lasted 20 minutes or two hours.
        weight = 1 / long.groupby(["run", "n_history"])["minute"].transform("size")
        self.model.fit(self.features(long), long["actual"] - long["bayes_hr"], sample_weight=weight / weight.mean())
        return self

    def predict(self, long):
        return long["bayes_hr"].to_numpy() + self.model.predict(self.features(long))
