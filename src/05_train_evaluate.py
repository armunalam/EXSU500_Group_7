"""Step 5: tune every model on the training data, then evaluate its predicted risks once on the test data.

Each model outputs a risk: the predicted probability of death within 12 months (see models.py).
For each scenario in data/splits/splits.csv and each model:
  1. Hyperparameters are chosen by 5-fold stratified cross-validation on the TRAINING rows only
     (A, B: the whole source cohort; C: train + val). Selection metric: out-of-fold AUROC.
  2. Also from the out-of-fold training predictions: the Youden threshold (used only for the
     supplementary sensitivity / specificity) and the tertile cut points for the risk plot.
  3. The model is refitted on all training rows and its risks on the test rows are scored ONCE.
     All models share the same bootstrap resamples, so Model B minus Model A is a paired comparison.
Preprocessing (imputation, scaling, one-hot) is part of the pipeline, so it is refitted inside every fold.

Model B (contenders + MRI volumes) runs only when config.VOLUMES_FILE exists.

Outputs (results/modelling/): metrics_long.csv, paired_differences.csv, decision_curves.csv,
test_predictions.csv, cv_summary.csv, coefficients.csv. Fitted Model A logistic and Cox pipelines
for scenario A go to models/.

Usage:
    python src/05_train_evaluate.py                    # everything
    python src/05_train_evaluate.py --scenarios A_upenn_to_ucsf --models logreg cox_ph --n-boot 200
"""
import argparse
import json
import os
import time

os.environ["PYTHONWARNINGS"] = "ignore"  # inherited by joblib workers (convergence warnings etc.)
# Single-threaded BLAS: the arrays here are tiny and multi-threading made the bootstrap ~50x slower.
# Parallelism comes from joblib (one process per CV fit) instead.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline

from config import (AGE_RANGE, DATA_PROCESSED, DATA_SPLITS, DCA_THRESHOLDS, DEPLOY_SCENARIO, HORIZON_DAYS,
                    MANIFEST_FILE, MODELS_DIR, N_BOOT, N_FOLDS, N_RISK_GROUPS, RESULTS_MODELLING, SEED, TAU_DAYS,
                    VOLUMES_FILE)
from metrics import auc_rank, decision_curve, evaluate, km_risk, youden_threshold
from models import MODELS
from preprocessing import PREDICTORS, VOLUMES, build_preprocessor


def features(name):
    return PREDICTORS + (VOLUMES if MODELS[name].model_set == "B" else [])


def build_pipeline(name, params):
    spec = MODELS[name]
    prep = build_preprocessor(drop_reference=not spec.tree, **spec.preprocessor_kwargs)
    return Pipeline([("prep", prep), ("model", spec.estimator(**params))])


def fit_predict(name, params, train, test):
    """Fit on `train` (Cox: all rows; classifiers: rows with a known 12-month outcome); return test risks."""
    spec = MODELS[name]
    if spec.survival:
        d, y = train, np.column_stack([train.time_days.values, train.event.values])
    else:
        d = train[train.death_12m.notna()]
        y = d.death_12m.values.astype(int)
    pipe = build_pipeline(name, params).fit(d[features(name)], y)
    return pipe, pipe.predict_proba(test[features(name)])[:, 1]


def cv_task(name, params, train, tr, va):
    return va, fit_predict(name, params, train.iloc[tr], train.iloc[va])[1]


def tune(name, train, folds, n_jobs):
    """Pick the grid point with the best pooled out-of-fold AUROC. Returns params, oof risks, auroc."""
    grid = list(ParameterGrid(MODELS[name].grid)) or [{}]
    tasks = [(gi, tr, va) for gi in range(len(grid)) for tr, va in folds]
    out = Parallel(n_jobs=n_jobs)(delayed(cv_task)(name, grid[gi], train, tr, va) for gi, tr, va in tasks)
    known = train.death_12m.notna().values
    best = (-1.0, None, None)
    for gi, params in enumerate(grid):
        oof = np.full(len(train), np.nan)
        for (g, _, _), (va, p) in zip(tasks, out):
            if g == gi:
                oof[va] = p
        auc = auc_rank(train.death_12m[known].astype(int), oof[known])
        if auc > best[0]:
            best = (auc, params, oof)
    return best[1], best[2], best[0]


def load_data():
    data = pd.read_csv(DATA_PROCESSED / "all_harmonised.csv")
    if not VOLUMES_FILE.exists():
        print(f"Model B skipped: {VOLUMES_FILE} not found (needs columns patient_id, {', '.join(VOLUMES)}).")
        return data, False
    vol = pd.read_csv(VOLUMES_FILE)
    missing = [c for c in ["patient_id"] + VOLUMES if c not in vol]
    if missing:
        raise SystemExit(f"{VOLUMES_FILE} is missing columns {missing}")
    assert vol.patient_id.is_unique, "volumes file has more than one row per patient"
    data = data.merge(vol[["patient_id"] + VOLUMES], on="patient_id", how="left")
    print(f"Model B enabled: volumes for {data[VOLUMES[0]].notna().sum()} of {len(data)} patients "
          f"(missing values are median-imputed inside each training fold).")
    return data, True


def model_file(name):
    return f"{name}_upenn_trained.joblib"


def write_manifest(model_names, rows, train, test):
    """Describe the saved models for the web app: files, inputs, and their test results."""
    import sklearn

    def metric(name, m):
        r = next(r for r in rows if r["model"] == name and r["metric"] == m)
        return {"estimate": round(r["estimate"], 3), "ci95": [round(r["ci_low"], 3), round(r["ci_high"], 3)]}

    manifest = {
        "output": f"risk_12m: predicted probability (0-1) of death within {HORIZON_DAYS} days of surgery",
        "notice": "Course prototype for research and education only. Not a medical device and not for clinical use.",
        "trained_on": f"UPenn-GBM, n = {len(train)} (scenario {DEPLOY_SCENARIO})",
        "validated_on": f"UCSF-PDGM resected patients, n = {len(test)}, tested once",
        "inputs": {
            "age": {"type": "number", "unit": "years", "min": AGE_RANGE[0], "max": AGE_RANGE[1], "required": True},
            "sex": {"type": "category", "values": ["F", "M"], "required": True},
            "eor": {"type": "category", "values": ["GTR", "non-GTR"], "required": False,
                    "note": "extent of resection: gross total vs not; leave empty if unknown"},
            "mgmt": {"type": "category", "values": ["methylated", "unmethylated"], "required": False,
                     "note": "MGMT promoter status; leave empty if not tested or indeterminate"},
        },
        "versions": {"python-packages": {"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                                         "pandas": pd.__version__, "joblib": joblib.__version__}},
        "models": [{"key": k, "label": MODELS[k].label, "file": model_file(k), "model_set": MODELS[k].model_set,
                    "test_results_ucsf": {m: metric(k, m) for m in ["auroc", "uno_c", "scaled_brier", "oe_ratio"]}}
                   for k in model_names],
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(model_names)} validated models and {MANIFEST_FILE.name} to {MODELS_DIR}")


def save(df, name, keys):
    """Write a result file, keeping rows from earlier runs for scenario/model combinations not rerun."""
    path = RESULTS_MODELLING / name
    if path.exists() and len(df):
        old = pd.read_csv(path)
        done = set(df[keys].drop_duplicates().apply(tuple, axis=1))
        old = old[~old[keys].apply(tuple, axis=1).isin(done)]
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="*")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    RESULTS_MODELLING.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    data, has_volumes = load_data()
    splits = pd.read_csv(DATA_SPLITS / "splits.csv")
    available = [k for k in MODELS if MODELS[k].model_set == "A" or has_volumes]
    model_names = [k for k in (args.models or available) if k in available]
    scenarios = args.scenarios or list(splits.scenario.unique())
    pairs = [(k, MODELS[k].pair) for k in model_names if MODELS[k].pair in model_names]

    metric_rows, paired_rows, dca_rows, pred_frames, cv_rows, coef_rows = [], [], [], [], [], []
    for scenario in scenarios:
        s = splits[splits.scenario == scenario].merge(data, on="patient_id")
        train = s[s.role.isin(["train", "val"])].reset_index(drop=True)  # val is pooled for CV tuning
        test = s[s.role == "test"].reset_index(drop=True)
        assert not set(train.patient_id) & set(test.patient_id)
        outcome = train.death_12m.map({0.0: "alive12", 1.0: "dead12"}).fillna("censored")
        folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(train, train.cohort + outcome))
        null_risk = km_risk(train.time_days, train.event, HORIZON_DAYS)  # "knowing nothing" for scaled Brier
        if scenario == DEPLOY_SCENARIO and not args.models:
            for old in MODELS_DIR.glob("*.joblib"):  # remove files of models no longer in the report
                old.unlink()
        print(f"\n=== {scenario}: train {len(train)}, test {len(test)} "
              f"({test.death_12m.notna().sum()} with a known 12-month outcome); training-cohort 12-month risk {null_risk:.2f}")

        risks, thresholds = {}, {}
        preds = test[["patient_id", "cohort", "time_days", "event", "death_12m"]].assign(scenario=scenario)
        for name in model_names:
            t0 = time.time()
            params, oof, cv_auc = tune(name, train, folds, args.n_jobs)
            known = train.death_12m.notna().values
            thresholds[name] = youden_threshold(train.death_12m[known], oof[known])
            cuts = np.quantile(oof, np.arange(1, N_RISK_GROUPS) / N_RISK_GROUPS)  # risk-plot groups, training data
            pipe, p_test = fit_predict(name, params, train, test)  # the one and only look at the test rows
            risks[name] = p_test
            pred_frames.append(preds.assign(model=name, risk_12m=p_test, risk_group=np.digitize(p_test, cuts) + 1))
            cv_rows.append({"scenario": scenario, "model": name, "best_params": json.dumps(params, default=str),
                            "cv_oof_auroc": cv_auc, "youden_threshold": thresholds[name],
                            "risk_group_cuts": json.dumps([round(c, 4) for c in cuts])})
            dca_rows += [{"scenario": scenario, "model": name, **r}
                         for r in decision_curve(p_test, test.time_days, test.event, HORIZON_DAYS, DCA_THRESHOLDS)]
            if name in ("logreg", "cox_ph", "logreg_mri", "cox_ph_mri"):
                feats = pipe["prep"].get_feature_names_out()
                coef_rows += [{"scenario": scenario, "model": name, "feature": f, "coef": c}
                              for f, c in zip(feats, pipe["model"].coef_.ravel())]
            if scenario == DEPLOY_SCENARIO:  # the validated models, for the web app
                joblib.dump(pipe, MODELS_DIR / model_file(name))
            print(f"  {name:<18} cv AUROC {cv_auc:.3f} | {time.time() - t0:4.1f}s | {params}")

        subsets = {"all": np.ones(len(test), bool)}
        if scenario == "C_merged":  # report each cohort's share of the merged test set separately
            subsets |= {f"{c} part only": (test.cohort == c).values for c in sorted(test.cohort.unique())}
        for subset, mask in subsets.items():
            rows, paired, info = evaluate({k: r[mask] for k, r in risks.items()}, test.time_days[mask],
                                          test.event[mask], thresholds, null_risk, HORIZON_DAYS, TAU_DAYS,
                                          args.n_boot, SEED, pairs)
            metric_rows += [{"scenario": scenario, "test_subset": subset, **r, **info} for r in rows]
            paired_rows += [{"scenario": scenario, "test_subset": subset, **r} for r in paired]
        summary = pd.DataFrame([r for r in metric_rows if r["scenario"] == scenario and r["test_subset"] == "all"])
        summary = summary.pivot(index="model", columns="metric", values="estimate").loc[model_names]
        print(summary[["auroc", "td_auc", "uno_c", "scaled_brier", "oe_ratio"]].round(3).to_string())
        if scenario == DEPLOY_SCENARIO and not args.models:  # partial runs keep the last full manifest
            write_manifest(model_names, [r for r in metric_rows if r["scenario"] == scenario and r["test_subset"] == "all"],
                           train, test)

    save(pd.DataFrame(metric_rows), "metrics_long.csv", ["scenario", "model"])
    save(pd.DataFrame(dca_rows), "decision_curves.csv", ["scenario", "model"])
    save(pd.concat(pred_frames), "test_predictions.csv", ["scenario", "model"])
    save(pd.DataFrame(cv_rows), "cv_summary.csv", ["scenario", "model"])
    if coef_rows:
        save(pd.DataFrame(coef_rows), "coefficients.csv", ["scenario", "model"])
    paired_path = RESULTS_MODELLING / "paired_differences.csv"
    if paired_rows:
        save(pd.DataFrame(paired_rows), "paired_differences.csv", ["scenario", "model_b"])
    elif paired_path.exists() and not has_volumes:
        paired_path.unlink()  # stale Model B results from a run with volumes
    print(f"\nResults written to {RESULTS_MODELLING}")


if __name__ == "__main__":
    main()
