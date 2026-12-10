"""Extras the interface adds on top of Armun's src/predict.py (which loads the models,
checks the inputs and predicts the risk):

  - each model's one-time UCSF-PDGM test results, read from models/manifest.json
  - a "what drives this estimate" explanation for one patient
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


MANIFEST = ROOT / "models" / "manifest.json"


def models_ready():
    return MANIFEST.exists()


def build_models(timeout=900):
    """Create models/ by running Armun's pipeline (run_all.py), as on any fresh copy of the repo
    (e.g. the deployed app, since models are not stored on GitHub). Uses the default settings,
    so the models and the test results in manifest.json match the paper.
    Returns (ok, last lines of the log). Success is judged by models/manifest.json existing,
    because the later report-only steps are not needed by the app."""
    try:
        result = subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT,
                                capture_output=True, text=True, timeout=timeout)
        log = result.stdout + result.stderr
    except subprocess.TimeoutExpired as e:
        log = f"run_all.py took longer than {timeout} s. {e}"
    return models_ready(), log[-3000:]


sys.path.insert(0, str(ROOT / "src"))  # Armun's pipeline: predict.py, models.py, config.py
from predict import list_models, load_model, manifest, predict_risk  # noqa: E402

DEFAULT_MODEL = "logreg"  # L2 logistic regression, the paper's reference model; shown first in the app

# Kaplan-Meier risk of death within 12 months in the UPenn-GBM training cohort (58.4% alive at
# 12 months, Table VI), shown in the app as the "average patient" reference point.
TRAINING_RISK = 0.42

FACTORS = ["age", "sex", "eor", "mgmt"]
LABELS = {"age": "Age", "sex": "Sex", "eor": "Extent of resection", "mgmt": "MGMT promoter"}
# MGMT is compared with "unknown" (which sits between the two results), so both a methylated and an
# unmethylated result show their effect. EOR is compared with gross total resection, the surgical goal.
REFERENCE = {"sex": "F", "eor": "GTR", "mgmt": "unknown"}


def eligibility_problems(idh_wildtype_confirmed, resected):
    """Reasons the model should not be used for this patient (empty list = eligible).
    The model was built only for resected IDH-wildtype glioblastoma."""
    problems = []
    if not idh_wildtype_confirmed:
        problems.append("The model is only valid for tumours confirmed IDH-wildtype (glioblastoma under WHO 2021). "
                        "It was not built for IDH-mutant or untested tumours.")
    if not resected:
        problems.append("The model is only valid after resection. Biopsy-only patients were excluded "
                        "when it was built, so no estimate is given.")
    return problems


def models_in_order():
    """(key, label) pairs for the dropdown, with the default model first."""
    models = list_models()
    return sorted(models, key=lambda m: m[0] != DEFAULT_MODEL)


def model_results(key):
    """The model's UCSF-PDGM results as (estimate, 95% CI) strings, e.g. ("0.67", "0.60–0.73")."""
    entry = next(m for m in manifest()["models"] if m["key"] == key)

    def pair(result):
        lo, hi = result["ci95"]
        return f"{result['estimate']:.2f}", f"{lo:.2f}–{hi:.2f}"

    r = entry["test_results_ucsf"]
    return {"auroc": pair(r["auroc"]), "oe": pair(r["oe_ratio"])}


def reference_age(key):
    """The training cohort's median age (stored in the pipeline's age imputer)."""
    return float(load_model(key)["prep"].named_transformers_["num"]["impute"].statistics_[0])


def explain(key, patient):
    """How much each factor moves this patient's risk ("what-if" explanation).

    For each factor: risk for this patient minus the risk if only that factor were changed
    to a reference value (median training age, female, gross total resection, MGMT unknown).
    Positive = this factor pushes the risk up. Works for any of the models.
    """
    patient = {f: patient.get(f) or "unknown" for f in FACTORS}
    reference = {"age": round(reference_age(key), 1), **REFERENCE}
    risk = predict_risk(key, patient)
    rows = []
    for factor in FACTORS:
        changed = {**patient, factor: reference[factor]}
        rows.append({
            "factor": LABELS[factor],
            "value": patient[factor],
            "compared with": reference[factor],
            "change in risk": risk - predict_risk(key, changed),
        })
    return pd.DataFrame(rows)
