"""Blend of Ridge and extremely randomized trees, chosen on development runs."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Blend:
    """Average the two members. Missing history falls back to the training median."""

    def __init__(self, columns, target, seed=0):
        self.columns = list(columns)
        self.target = target
        self.members = {
            "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10)),
            "trees": make_pipeline(
                SimpleImputer(strategy="median"),
                ExtraTreesRegressor(300, min_samples_leaf=8, max_features=0.5, n_jobs=-1, random_state=seed)),
        }

    def fit(self, frame):
        for member in self.members.values():
            member.fit(frame[self.columns], frame[self.target])
        return self

    def predict_members(self, frame):
        return {name: m.predict(frame[self.columns]) for name, m in self.members.items()}

    def predict(self, frame):
        return np.mean(list(self.predict_members(frame).values()), axis=0)


def rolling_folds(size, first=150, step=44):
    """Train on the oldest runs, score the next block, then move forward."""
    return [(np.arange(start), np.arange(start, min(start + step, size)))
            for start in range(first, size, step)]


def interval_width(residuals, level=0.80):
    """Split conformal half width from residuals of runs the model had not seen."""
    errors = np.sort(np.abs(residuals))
    rank = int(np.ceil((len(errors) + 1) * level))
    if rank > len(errors):
        raise ValueError("Not enough residuals for this interval level.")
    return float(errors[rank - 1])


def compare_errors(new, reference, block=10, draws=5000, seed=0):
    """Paired improvement with a block bootstrap, since nearby runs are related."""
    new, reference = np.abs(new), np.abs(reference)
    rng = np.random.default_rng(seed)
    n = len(new)
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    gains = 100 * (1 - new[index].mean(1) / reference[index].mean(1))
    low, high = np.percentile(gains, [2.5, 97.5])
    return {"mae_bpm": float(new.mean()), "reference_mae_bpm": float(reference.mean()),
            "improvement_percent": float(100 * (1 - new.mean() / reference.mean())),
            "interval_95_percent": [float(low), float(high)]}
