"""Step 5: tune every model on the training data, then evaluate once on the test data.

For each scenario in data/splits/splits.csv and each model in models.py:
  1. Hyperparameters are chosen by 5-fold stratified cross-validation on the TRAINING rows only
     (A, B: the whole source cohort; C: train + val). Selection metric: out-of-fold ROC-AUC.
  2. The decision threshold for accuracy / F1 / sensitivity / specificity is Youden's J on the
     out-of-fold predictions (training data only; majority-class baseline uses 0.5).
  3. The model is refitted on all training rows and scored on the test rows ONCE, with 95%
     bootstrap CIs. The test rows are not touched before this point.
Preprocessing (imputation, scaling, one-hot) is part of the pipeline, so it is refitted inside
every fold.

Outputs (results/modelling/): metrics_long.csv, test_predictions.csv, cv_summary.csv,
coefficients.csv.  Fitted logistic and Cox pipelines for scenario A go to models/.

Usage:
    python src/05_train_evaluate.py                    # everything
    python src/05_train_evaluate.py --scenarios C_merged --models logreg svm --n-boot 200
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

from config import DATA_PROCESSED, DATA_SPLITS, MODELS_DIR, N_BOOT, N_FOLDS, RESULTS_MODELLING, SEED
from metrics import evaluate, youden_threshold
from models import MODELS
from preprocessing import PREDICTORS, build_preprocessor


def build_pipeline(name, params):
    spec = MODELS[name]
    prep = build_preprocessor(drop_reference=not spec.tree, **spec.preprocessor_kwargs)
    return Pipeline([("prep", prep), ("model", spec.estimator(**params))])


def fit_predict(name, params, train, test):
    """Fit on `train` (survival models: all rows; classifiers: rows with a 12-month label)."""
    spec = MODELS[name]
    if spec.survival:
        d, y = train, np.column_stack([train.time_days.values, train.event.values])
    else:
        d = train[train.death_12m.notna()]
        y = d.death_12m.values.astype(int)
    pipe = build_pipeline(name, params).fit(d[PREDICTORS], y)
    return pipe, pipe.predict_proba(test[PREDICTORS])[:, 1]


def cv_task(name, params, train, tr, va):
    return va, fit_predict(name, params, train.iloc[tr], train.iloc[va])[1]


def tune(name, train, folds, n_jobs):
    """Pick the grid point with the best pooled out-of-fold ROC-AUC. Returns params, oof preds, auc."""
    grid = list(ParameterGrid(MODELS[name].grid)) or [{}]
    tasks = [(gi, tr, va) for gi in range(len(grid)) for tr, va in folds]
    out = Parallel(n_jobs=n_jobs)(delayed(cv_task)(name, grid[gi], train, tr, va) for gi, tr, va in tasks)
    labelled = train.death_12m.notna().values
    best = (-1.0, None, None)
    for gi, params in enumerate(grid):
        oof = np.full(len(train), np.nan)
        for (g, _, _), (va, p) in zip(tasks, out):
            if g == gi:
                oof[va] = p
        auc = roc_auc_score(train.death_12m[labelled], oof[labelled])
        if auc > best[0]:
            best = (auc, params, oof)
    return best[1], best[2], best[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="*")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    RESULTS_MODELLING.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PROCESSED / "all_harmonised.csv")
    splits = pd.read_csv(DATA_SPLITS / "splits.csv")
    model_names = args.models or list(MODELS)
    scenarios = args.scenarios or list(splits.scenario.unique())

    metric_rows, pred_frames, cv_rows, coef_rows = [], [], [], []
    for scenario in scenarios:
        s = splits[splits.scenario == scenario].merge(data, on="patient_id")
        train = s[s.role.isin(["train", "val"])].reset_index(drop=True)  # val is pooled for CV tuning
        test = s[s.role == "test"].reset_index(drop=True)
        assert not set(train.patient_id) & set(test.patient_id)
        outcome = train.death_12m.map({0.0: "alive12", 1.0: "dead12"}).fillna("censored")
        folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(train, train.cohort + outcome))
        print(f"\n=== {scenario}: train {len(train)} (labelled {train.death_12m.notna().sum()}), "
              f"test {len(test)} (labelled {test.death_12m.notna().sum()})")

        for name in model_names:
            t0 = time.time()
            spec = MODELS[name]
            params, oof, cv_auc = tune(name, train, folds, args.n_jobs)
            labelled = train.death_12m.notna().values
            thr = spec.fixed_threshold if spec.fixed_threshold is not None else \
                youden_threshold(train.death_12m[labelled], oof[labelled])
            pipe, p_test = fit_predict(name, params, train, test)  # the one and only look at the test rows

            subsets = {"all": np.ones(len(test), bool)}
            if scenario == "C_merged":  # report each cohort's share of the merged test set separately
                subsets |= {f"{c} part only": (test.cohort == c).values for c in sorted(test.cohort.unique())}
            for subset, mask in subsets.items():
                rows, info = evaluate(test.death_12m[mask], p_test[mask], test.time_days[mask], test.event[mask],
                                      thr, args.n_boot, SEED)
                metric_rows += [{"scenario": scenario, "test_subset": subset, "model": name, **r, **info} for r in rows]
            cv_rows.append({"scenario": scenario, "model": name, "best_params": json.dumps(params, default=str),
                            "cv_oof_auc": cv_auc, "threshold": thr})
            pred_frames.append(test[["patient_id", "cohort", "time_days", "event", "death_12m"]]
                               .assign(scenario=scenario, model=name, p_death_12m=p_test))
            if name in ("logreg", "cox_ph"):
                feats = pipe["prep"].get_feature_names_out()
                coef = pipe["model"].coef_.ravel()
                coef_rows += [{"scenario": scenario, "model": name, "feature": f, "coef": c} for f, c in zip(feats, coef)]
                if scenario == "A_upenn_to_ucsf":
                    joblib.dump(pipe, MODELS_DIR / f"{name}_upenn_trained.joblib")
            auc = next(r["estimate"] for r in metric_rows[-(len(rows) * len(subsets)):]
                       if r["metric"] == "roc_auc" and r["test_subset"] == "all" and r["model"] == name)
            print(f"  {name:<18} cv AUC {cv_auc:.3f} | test AUC {auc:.3f} | {time.time() - t0:5.1f}s | {params}")

    def save(df, name):  # merge with earlier runs so partial reruns do not wipe other scenarios/models
        path = RESULTS_MODELLING / name
        if path.exists():
            old = pd.read_csv(path)
            keys = [c for c in ("scenario", "model") if c in df]
            done = df[keys].drop_duplicates().apply(tuple, axis=1)
            old = old[~old[keys].apply(tuple, axis=1).isin(set(done))]
            df = pd.concat([old, df], ignore_index=True)
        df.to_csv(path, index=False)

    save(pd.DataFrame(metric_rows), "metrics_long.csv")
    save(pd.concat(pred_frames), "test_predictions.csv")
    save(pd.DataFrame(cv_rows), "cv_summary.csv")
    if coef_rows:
        save(pd.DataFrame(coef_rows), "coefficients.csv")
    print(f"\nResults written to {RESULTS_MODELLING}")


if __name__ == "__main__":
    main()
