"""Evaluation metrics and bootstrap confidence intervals.

Classification metrics use the patients with a known 12-month outcome (y is NaN for patients
censored before 12 months). The C-index uses every test patient with its observed time and event,
with the predicted P(death by 12 months) as the risk score.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

METRICS = ["roc_auc", "auprc", "accuracy", "f1", "sensitivity", "specificity", "brier", "c_index"]


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (chosen on training data only)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def comparable_pairs(time, event):
    """comp[i, j] = True when patient i died and patient j was still under observation later."""
    time, event = np.asarray(time, float), np.asarray(event)
    return (event[:, None] == 1) & (time[:, None] < time[None, :])


def concordance_matrix(risk, comp):
    risk = np.asarray(risk, float)
    return comp * ((risk[:, None] > risk[None, :]) + 0.5 * (risk[:, None] == risk[None, :]))


def _classification(y, p, thr):
    pred = p >= thr
    tp, tn = (pred & (y == 1)).sum(), (~pred & (y == 0)).sum()
    fp, fn = (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
    out = {
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "brier": brier_score_loss(y, p),
    }
    if len(np.unique(y)) == 2:
        out["roc_auc"] = roc_auc_score(y, p)
        out["auprc"] = average_precision_score(y, p)
    return out


def calibration_slope_intercept(y, p):
    """Slope and intercept of a logistic recalibration y ~ logit(p) (ideal: slope 1, intercept 0)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    if np.std(z) < 1e-9:
        return np.nan, np.nan
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def evaluate(y, p, time, event, threshold, n_boot, seed):
    """Point estimates and 95% percentile-bootstrap CIs. Returns a list of row dicts.

    y: 0/1 with NaN where unknown; p: predicted P(death by 12 months) for every patient.
    Patients are resampled jointly, so classification metrics and the C-index share resamples.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    time, event = np.asarray(time, float), np.asarray(event, int)
    known = ~np.isnan(y)
    comp = comparable_pairs(time, event)
    conc = concordance_matrix(p, comp)

    est = _classification(y[known].astype(int), p[known], threshold)
    est["c_index"] = conc.sum() / comp.sum()

    rng = np.random.default_rng(seed)
    n = len(y)
    boots = {m: [] for m in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        w = np.bincount(idx, minlength=n).astype(float)
        den = w @ comp @ w
        if den > 0:
            boots["c_index"].append((w @ conc @ w) / den)
        yb, pb = y[idx], p[idx]
        kb = ~np.isnan(yb)
        if kb.sum() < 10 or len(np.unique(yb[kb])) < 2:
            continue
        for m, v in _classification(yb[kb].astype(int), pb[kb], threshold).items():
            boots[m].append(v)

    rows = []
    for m in METRICS:
        b = np.array(boots[m], float)
        b = b[~np.isnan(b)]
        lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) >= 50 else (np.nan, np.nan)
        rows.append({"metric": m, "estimate": est.get(m, np.nan), "ci_low": lo, "ci_high": hi})
    slope, intercept = calibration_slope_intercept(y[known].astype(int), p[known])
    rows += [{"metric": "calibration_slope", "estimate": slope, "ci_low": np.nan, "ci_high": np.nan},
             {"metric": "calibration_intercept", "estimate": intercept, "ci_low": np.nan, "ci_high": np.nan}]
    n_info = {"n_test": int(n), "n_labelled": int(known.sum()), "prevalence_12m": float(np.mean(y[known])),
              "threshold": float(threshold)}
    return rows, n_info
