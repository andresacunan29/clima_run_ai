"""Write the planner's local model file from the private feature tables.

The planner uses Ridge with the four v1 inputs. On held-out runs it did about as
well as the larger blend for late run heart rate, and it needs no extra libraries.

Usage from the repository root:
    python -m model_v2.export PATH_TO/processed/expanded
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import V1, candidate_errors, load_primary, rolling, v1_model
from .features import HISTORY, PLAN, WEATHER
from .model import interval_width

TARGET = "late_hr_bpm"


def build_bundle(dev, test):
    columns = PLAN + WEATHER + HISTORY[TARGET]
    fitted = v1_model().fit(dev[V1], dev[TARGET])
    scaler, ridge = fitted[0], fitted[-1]
    errors = candidate_errors(dev, test, columns, TARGET)
    middle = (dev[V1] - dev[V1].median()).div(dev[V1].std()).pow(2).sum(axis=1).idxmin()
    return {
        "version": 2,
        "features": V1,
        "coefficients": ridge.coef_.tolist(),
        "means": scaler.mean_.tolist(),
        "scales": scaler.scale_.tolist(),
        "intercept": float(ridge.intercept_),
        "interval_80_bpm": interval_width(rolling(dev, columns, TARGET)["v1_inputs"]),
        "test_runs": len(test),
        "test_mae_bpm": float(np.abs(errors["v1_inputs"]).mean()),
        "test_recent_average_mae_bpm": float(np.abs(errors["recent_average"]).mean()),
        "example": dev.loc[middle, V1].tolist(),
        "support_rows": dev[V1].to_numpy().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "clima_run_demo/runtime/model.json")
    args = parser.parse_args()
    _, dev, test = load_primary(args.folder)
    bundle = build_bundle(dev, test)
    args.output.parent.mkdir(exist_ok=True)
    args.output.write_text(json.dumps(bundle, allow_nan=False, indent=1))
    print(f"Saved {args.output}. Keep this file local. It contains per run history.")


if __name__ == "__main__":
    main()
