"""Models compared in the study. Settings are fixed ahead of time, not tuned per runner."""
import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .data import CALENDAR, FORM, HISTORY, PLAN, design

INPUTS = PLAN + CALENDAR + FORM + HISTORY


def learners(seed=0):
    return {
        "ridge": make_pipeline(SimpleImputer(), StandardScaler(), Ridge(10)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestRegressor(
            150, min_samples_leaf=20, max_features=0.4, max_samples=0.4, n_jobs=1, random_state=seed)),
        "xgboost": XGBRegressor(n_estimators=250, learning_rate=0.04, max_depth=4, min_child_weight=40, subsample=0.7,
                                colsample_bytree=0.6, reg_lambda=20, n_jobs=1, random_state=seed),
        "catboost": CatBoostRegressor(iterations=300, learning_rate=0.05, depth=5, l2_leaf_reg=20, thread_count=1,
                                      verbose=False, allow_writing_files=False, random_seed=seed),
        "neural_net": make_pipeline(SimpleImputer(), StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1.0, learning_rate_init=0.002, early_stopping=True, max_iter=200, random_state=seed)),
    }


class Personalized:
    """Learn, from other runners, how to correct the shrunken personal line.

    The learner predicts the gap between the actual heart rate and `bayes_hr`, so a
    runner with no history falls back to the general line plus what the plan says.
    """

    def __init__(self, learner, target, inputs=INPUTS):
        self.learner, self.target, self.inputs = learner, target, inputs

    def fit(self, table):
        self.learner.fit(self.features(table), table[self.target] - table["bayes_hr"])
        return self

    def features(self, table):
        """Express past heart rates relative to the personal line so they transfer between people."""
        x = table[self.inputs].astype(float).copy()
        for name in ("past_hr", "recent_hr", "similar_hr"):
            if name in x:
                x[name] -= table["bayes_hr"]
        return x

    def predict(self, table):
        return table["bayes_hr"].to_numpy() + np.asarray(self.learner.predict(self.features(table))).ravel()


def individual_line(runs, table, target, size):
    """Ridge line fitted only on the runner's own last `size` runs."""
    result = []
    for name, group in table.groupby("runner", sort=False):
        own = runs[runs["runner"] == name].sort_values("start")
        place = {index: i for i, index in enumerate(own.index)}
        x, y = design(own["pace"].to_numpy(), own["log_minutes"].to_numpy())[:, 1:], own[target].to_numpy()
        for index in group.index:
            i = place[index]
            past = slice(i - size, i)
            center, level = x[past].mean(axis=0), y[past].mean()
            a = x[past] - center
            slope = np.linalg.solve(a.T @ a + np.eye(2), a.T @ (y[past] - level))
            result.append(level + (x[i] - center) @ slope)
    return np.array(result)
