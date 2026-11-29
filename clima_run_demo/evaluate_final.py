"""Score frozen predictions on the original chronological test allocation."""
import argparse
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
from planner import FIELDS, compare, estimate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="Path to candidates_with_weather_v1.csv")
args = parser.parse_args()
root = Path(__file__).resolve().parent
bundle = json.loads((root / "runtime/model.json").read_text())
if hashlib.sha256(args.source.read_bytes()).hexdigest() != bundle["source_sha256"]:
    raise SystemExit("Input file does not match the frozen notebook export.")
with args.source.open(newline="", encoding="utf-8") as file:
    test = [row for row in csv.DictReader(file) if row["split"] == "test"
            and row["review_status"] == "not_reviewed" and row["weather_status"] == "matched"]
if not test or len({row["workout_id"] for row in test}) != len(test):
    raise SystemExit("Check the eligible test allocation.")

errors, baseline_errors, compared = [], [], 0
for row in test:
    values = {key: float(row[key]) for key in FIELDS}
    actual = float(row["drift_bpm"])
    errors.append(abs(estimate(bundle, values) - actual))
    baseline_errors.append(abs(bundle["baseline_bpm"] - actual))
    compared += compare(bundle, tuple(values.values()))[0] == "compared"
report = {
    "eligible_test_runs": len(test),
    "ridge_mae_bpm": sum(errors) / len(errors),
    "ridge_rmse_bpm": sqrt(sum(error ** 2 for error in errors) / len(errors)),
    "training_mean_baseline_mae_bpm": sum(baseline_errors) / len(errors),
    "plans_with_support_for_both_paces": compared,
    "notes": "Historical inputs. The one pending test workout is excluded. Only the observed pace has a measured outcome.",
}
output = root / "evidence/final_test.json"
output.parent.mkdir(exist_ok=True)
with output.open("x", encoding="utf-8") as file:
    json.dump(report, file, allow_nan=False, indent=2)
print(json.dumps(report, indent=2))
print(f"Saved {output}")
