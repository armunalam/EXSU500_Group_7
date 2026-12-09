"""Load the validated models and predict one patient's 12-month risk (for the web app).

The models are the scenario-A fits (trained on UPenn, validated once on UCSF), saved by
05_train_evaluate.py as models/<key>_upenn_trained.joblib, with models/manifest.json listing
each model's key, label, file and test results. Use the manifest to fill the app's model dropdown.

In Python:
    import sys; sys.path.insert(0, "src")
    from predict import list_models, predict_risk
    list_models()        # [("age_only_logreg", "Logistic regression, age only (baseline)"), ...]
    predict_risk("logreg", {"age": 65, "sex": "M", "eor": "GTR", "mgmt": "methylated"})   # -> 0.18

From the command line:
    python src/predict.py --model cox_ph --age 65 --sex M --eor GTR --mgmt methylated
    python src/predict.py --list

Loading a joblib file runs code from it, so only load files produced by this pipeline. The app must
use the package versions recorded in the manifest (requirements.txt), and src/ must be importable
because the Cox model is defined in src/models.py.
"""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # so the saved pipelines can find models.py

import joblib
import pandas as pd

from config import MANIFEST_FILE, MODELS_DIR


@lru_cache(maxsize=1)
def manifest():
    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(f"{MANIFEST_FILE} not found: run `python run_all.py` first.")
    return json.loads(MANIFEST_FILE.read_text())


def list_models():
    """(key, label) for every saved model, in the order the report uses."""
    return [(m["key"], m["label"]) for m in manifest()["models"]]


@lru_cache(maxsize=None)
def load_model(key):
    entry = next((m for m in manifest()["models"] if m["key"] == key), None)
    if entry is None:
        raise ValueError(f"Unknown model '{key}'. Choose one of: {', '.join(k for k, _ in list_models())}")
    return joblib.load(MODELS_DIR / entry["file"])


def validate(patient):
    """Check one patient's inputs against the manifest and return a one-row DataFrame.

    Raises ValueError with a readable message for anything invalid, so the app can show it.
    Empty / None / "unknown" for EOR or MGMT means not known.
    """
    spec = manifest()["inputs"]
    row = {}
    try:
        age = float(patient.get("age"))
    except (TypeError, ValueError):
        raise ValueError("Age is required and must be a number.") from None
    if math.isnan(age) or not spec["age"]["min"] <= age <= spec["age"]["max"]:
        raise ValueError(f"Age must be between {spec['age']['min']} and {spec['age']['max']} years.")
    row["age"] = age
    for field in ("sex", "eor", "mgmt"):
        value = patient.get(field)
        value = None if value is None or str(value).strip().lower() in ("", "unknown", "none", "nan") else str(value).strip()
        allowed = spec[field]["values"]
        if value is None:
            if spec[field]["required"]:
                raise ValueError(f"{field} is required ({' or '.join(allowed)}).")
            row[field] = "unknown"  # the same level the pipeline gives missing values during training
            continue
        match = next((a for a in allowed if a.lower() == value.lower()), None)
        if match is None:
            raise ValueError(f"{field} must be one of {', '.join(allowed)} (got '{value}').")
        row[field] = match
    return pd.DataFrame([row])


def predict_risk(key, patient):
    """Predicted probability (0-1) of death within 12 months of surgery for one patient."""
    return float(load_model(key).predict_proba(validate(patient))[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list the available models")
    parser.add_argument("--model")
    parser.add_argument("--age")
    parser.add_argument("--sex")
    parser.add_argument("--eor")
    parser.add_argument("--mgmt")
    args = parser.parse_args()
    if args.list or not args.model:
        for key, label in list_models():
            print(f"{key:<18} {label}")
        return
    try:
        risk = predict_risk(args.model, {"age": args.age, "sex": args.sex, "eor": args.eor, "mgmt": args.mgmt})
    except ValueError as e:
        sys.exit(f"Invalid input: {e}")
    print(f"{args.model}: predicted risk of death within 12 months = {100 * risk:.1f}%")
    print(manifest()["notice"])


if __name__ == "__main__":
    main()
