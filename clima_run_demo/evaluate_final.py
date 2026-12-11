"""Score frozen predictions or audit coverage on the validation allocation."""
import argparse
import csv
import hashlib
import json
from math import sqrt
from pathlib import Path
from planner import FIELDS, MIN_MATCHES, compare, estimate


def audit_coverage(rows, bundle):
    """Compare support policies using errors at the recorded pace only."""
    observations = []
    for row in rows:
        values = {key: float(row[key]) for key in FIELDS}
        actual = float(row["drift_bpm"])
        _, options = compare(bundle, tuple(values.values()))
        observations.append((
            min(option["matches"] for option in options),
            abs(estimate(bundle, values) - actual),
            abs(bundle["baseline_bpm"] - actual),
        ))

    policies = []
    for threshold in sorted({5, MIN_MATCHES, 15}):
        supported = [(ridge, baseline) for matches, ridge, baseline in observations
                     if matches >= threshold]
        count = len(supported)
        policies.append({
            "minimum_matches_per_pace": threshold,
            "plans_with_support_for_both_paces": count,
            "coverage_fraction": count / len(rows),
            "supported_recorded_pace_ridge_mae_bpm": (
                sum(ridge for ridge, _ in supported) / count if count else None
            ),
            "supported_recorded_pace_baseline_mae_bpm": (
                sum(baseline for _, baseline in supported) / count if count else None
            ),
        })
    return {
        "split": "validation",
        "eligible_runs": len(rows),
        "current_minimum_matches_per_pace": MIN_MATCHES,
        "policies": policies,
        "notes": (
            "Exploratory historical replay. Error is measured only for the recorded "
            "pace. Each policy's baseline is scored on the same supported rows as "
            "Ridge. Use fresh data to confirm any policy selected from this audit."
        ),
    }

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="Path to candidates_with_weather_v1.csv")
parser.add_argument("--coverage-audit", action="store_true",
                    help="Print aggregate validation coverage and error by match threshold")
args = parser.parse_args()
root = Path(__file__).resolve().parent
bundle = json.loads((root / "runtime/model.json").read_text())
if hashlib.sha256(args.source.read_bytes()).hexdigest() != bundle["source_sha256"]:
    raise SystemExit("Input file does not match the frozen notebook export.")
split = "validation" if args.coverage_audit else "test"
with args.source.open(newline="", encoding="utf-8") as file:
    rows = [row for row in csv.DictReader(file) if row["split"] == split
            and row["review_status"] == "not_reviewed" and row["weather_status"] == "matched"]
if not rows or len({row["workout_id"] for row in rows}) != len(rows):
    raise SystemExit(f"Check the eligible {split} allocation.")

if args.coverage_audit:
    print(json.dumps(audit_coverage(rows, bundle), allow_nan=False, indent=2))
    raise SystemExit(0)

errors, baseline_errors, compared = [], [], 0
for row in rows:
    values = {key: float(row[key]) for key in FIELDS}
    actual = float(row["drift_bpm"])
    errors.append(abs(estimate(bundle, values) - actual))
    baseline_errors.append(abs(bundle["baseline_bpm"] - actual))
    compared += compare(bundle, tuple(values.values()))[0] == "compared"
report = {
    "eligible_test_runs": len(rows),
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
