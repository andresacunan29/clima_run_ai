"""Run via the README cell, using the model already fitted in your notebook."""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np

from planner import FEATURES, FIELDS, compare, estimate

if __name__ != "__main__":
    raise RuntimeError("Use the notebook export cell shown in README.md.")

pipeline = fitted["Ridge: pace + duration + weather"]
if tuple(pipeline.feature_names_in_) != FEATURES:
    raise ValueError("The notebook feature order differs from the frozen app contract.")
if len(train) != 277 or len(valid) != 93:
    raise ValueError("Expected the previously verified split of 277 training and 93 validation runs.")

scaler = pipeline.named_steps["standardscaler"]
ridge = pipeline.named_steps["ridge"]
bundle = {
    "version": 1,
    "source_sha256": hashlib.sha256(fitrec_path.read_bytes()).hexdigest(),
    "features": FEATURES,
    "coefficients": ridge.coef_.tolist(),
    "intercept": float(ridge.intercept_),
    "means": scaler.mean_.tolist(),
    "scales": scaler.scale_.tolist(),
    "baseline_bpm": float(train["drift_bpm"].mean()),
    "support_rows": train[list(FIELDS)].astype(float).to_numpy().tolist(),
    "validation_runs": len(valid),
    "validation_mae_bpm": float(scores.loc[
        scores["model"].eq("Ridge: pace + duration + weather"), "validation_MAE_bpm"
    ].item()),
    "validation_baseline_mae_bpm": float(scores.loc[
        scores["model"].eq("Training mean"), "validation_MAE_bpm"
    ].item()),
    "examples": {},
}

expected = pipeline.predict(valid[list(FEATURES)])
exported = [estimate(bundle, row) for row in valid[list(FEATURES)].to_dict("records")]
np.testing.assert_allclose(exported, expected, rtol=1e-12, atol=1e-12)

for case in ("case_345",):
    selected = valid.loc[valid["review_case"].eq(case), list(FIELDS)]
    if len(selected) != 1:
        raise ValueError(f"Expected one validation example for {case}.")
    values = selected.iloc[0].astype(float).tolist()
    result, options = compare(bundle, values)
    bundle["examples"][case] = {"values": values, "result": result}
    if case == "case_345" and (result != "compared" or [o["matches"] for o in options] != [16, 17]):
        raise ValueError("Historical demo counts changed. Check the notebook inputs before export.")

dest = Path(__file__).resolve().parent / "runtime" / "model.json"
dest.parent.mkdir(mode=0o700, exist_ok=True)
with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as file:
    temporary = Path(file.name)
    try:
        json.dump(bundle, file, allow_nan=False, indent=2)
        file.flush()
        os.fchmod(file.fileno(), 0o644)
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)

print("Exported the fitted Ridge model. All 93 validation predictions matched.")
print(f"Saved locally at {dest}")
