"""Evaluation of predicted 12-month risks, with censoring handled explicitly.

Patients censored before 12 months have an unknown 12-month outcome. The censoring-aware
metrics keep them through inverse-probability-of-censoring weights (IPCW): the censoring
distribution G(t) is a Kaplan-Meier estimate on the evaluation set, patients who died by
12 months get weight 1/G(T-), patients still followed past 12 months get weight 1/G(12 mo),
and patients censored earlier get weight 0 but still shape G.

Main metrics (all on the predicted risk, no threshold):
    auroc         AUROC for death within 12 months, patients with a known 12-month outcome only
    td_auc        time-dependent (cumulative/dynamic) AUROC at 12 months, IPCW
    uno_c         Uno's C, IPCW concordance of risk with survival time, truncated at TAU_DAYS
    scaled_brier  1 - Brier(model) / Brier(null), IPCW Brier at 12 months; null = the training
                  cohort's average 12-month risk for everyone ("knowing nothing")
    oe_ratio      observed (Kaplan-Meier) / mean predicted 12-month risk (calibration-in-the-large)
    cal_slope     calibration slope from an IPCW-weighted logistic fit of outcome on logit(risk)
Supplement (threshold = Youden's J on training predictions): auprc, sensitivity, specificity.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_curve

MAIN = ["auroc", "td_auc", "uno_c", "scaled_brier", "oe_ratio"]
SUPPLEMENT = ["auprc", "sensitivity", "specificity"]
PAIRED = ["auroc", "td_auc", "uno_c", "scaled_brier"]  # reported as Model B minus Model A


def kaplan_meier(time, event):
    """Event times and survival just after each (product-limit estimator)."""
    time, event = np.asarray(time, float), np.asarray(event, int)
    ut = np.unique(time[event == 1])
    if len(ut) == 0:
        return ut, np.ones(0)
    at_risk = len(time) - np.searchsorted(np.sort(time), ut, side="left")
    et = np.sort(time[event == 1])
    deaths = np.searchsorted(et, ut, side="right") - np.searchsorted(et, ut, side="left")
    return ut, np.cumprod(1 - deaths / at_risk)


def km_at(ut, surv, x, left=False):
    """Evaluate a KM step function at x (left=True gives the value just before x)."""
    x = np.atleast_1d(np.asarray(x, float))
    idx = np.searchsorted(ut, x, side="left" if left else "right") - 1
    out = np.ones(len(x))
    out[idx >= 0] = surv[idx[idx >= 0]]
    return out


def km_risk(time, event, t):
    """Kaplan-Meier risk of death by t, 1 - S(t)."""
    ut, s = kaplan_meier(time, event)
    return float(1 - km_at(ut, s, t)[0])


def auc_rank(y, p):
    """Mann-Whitney AUROC (ties count one half)."""
    y = np.asarray(y, int)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def youden_threshold(y, p):
    """Threshold maximising sensitivity + specificity - 1 (chosen on training data only)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


class EvalSet:
    """Censoring weights and comparable pairs for one evaluation set (shared by all models)."""

    def __init__(self, time, event, horizon, tau):
        time, event = np.asarray(time, float), np.asarray(event, int)
        self.n = len(time)
        gt, gs = kaplan_meier(time, 1 - event)  # censoring distribution G
        g_before = np.maximum(km_at(gt, gs, time, left=True), 1e-12)
        g_horizon = max(km_at(gt, gs, horizon)[0], 1e-12)
        self.case = (time <= horizon) & (event == 1)
        self.control = time > horizon
        self.labelled = self.case | self.control
        self.w = np.where(self.case, 1 / g_before, np.where(self.control, 1 / g_horizon, 0.0))
        self.y = self.case.astype(int)
        # Uno's C: patient i (died before tau) vs every patient j still at risk after T_i.
        self.uno_i = np.where((event == 1) & (time < tau))[0]
        self.uno_w = 1 / g_before[self.uno_i] ** 2
        self.uno_mask = time[None, :] > time[self.uno_i][:, None]
        self.observed_risk = km_risk(time, event, horizon)

    def brier(self, risk):
        r = np.asarray(risk, float)
        return float((self.w * np.where(self.case, (1 - r) ** 2, r ** 2)).sum() / self.n)

    def scores(self, risk, threshold, null_risk):
        r = np.asarray(risk, float)
        lab, y = self.labelled, self.y
        out = {"auroc": auc_rank(y[lab], r[lab])}

        cases, controls = np.where(self.case)[0], np.sort(r[self.control])
        if len(cases) and len(controls):
            below = np.searchsorted(controls, r[cases], side="left")
            ties = np.searchsorted(controls, r[cases], side="right") - below
            out["td_auc"] = float((self.w[cases] * (below + 0.5 * ties) / len(controls)).sum() / self.w[cases].sum())
        else:
            out["td_auc"] = np.nan

        ri = r[self.uno_i][:, None]
        conc = (ri > r[None, :]) + 0.5 * (ri == r[None, :])
        den = (self.uno_w[:, None] * self.uno_mask).sum()
        out["uno_c"] = float((self.uno_w[:, None] * self.uno_mask * conc).sum() / den) if den > 0 else np.nan

        b_null = self.brier(np.full(self.n, null_risk))
        out["scaled_brier"] = 1 - self.brier(r) / b_null if b_null > 0 else np.nan
        out["oe_ratio"] = self.observed_risk / r.mean()

        yl, rl = y[lab], r[lab]
        pred = rl >= threshold
        out["sensitivity"] = (pred & (yl == 1)).sum() / max((yl == 1).sum(), 1)
        out["specificity"] = (~pred & (yl == 0)).sum() / max((yl == 0).sum(), 1)
        out["auprc"] = average_precision_score(yl, rl) if 0 < yl.sum() < len(yl) else np.nan
        return out

    def calibration_slope(self, risk):
        r = np.clip(np.asarray(risk, float), 1e-6, 1 - 1e-6)
        lab = self.labelled
        z = np.log(r / (1 - r))[lab].reshape(-1, 1)
        if np.std(z) < 1e-9:
            return np.nan
        fit = LogisticRegression(C=1e6, max_iter=1000).fit(z, self.y[lab], sample_weight=self.w[lab])
        return float(fit.coef_[0, 0])


def evaluate(risks, time, event, thresholds, null_risk, horizon, tau, n_boot, seed, pairs=()):
    """Score several models on the same patients with shared bootstrap resamples.

    risks: {model: predicted 12-month risk per patient}; thresholds: {model: threshold}.
    pairs: (model_b, model_a) tuples reported as paired differences B - A.
    Returns (rows, paired_rows) of dicts with estimate and 95% percentile-bootstrap CI.
    """
    time, event = np.asarray(time, float), np.asarray(event, int)
    risks = {k: np.asarray(v, float) for k, v in risks.items()}
    full = EvalSet(time, event, horizon, tau)
    point = {k: full.scores(r, thresholds[k], null_risk) for k, r in risks.items()}

    rng = np.random.default_rng(seed)
    boots = {k: [] for k in risks}
    for _ in range(n_boot):
        idx = rng.integers(0, len(time), len(time))
        es = EvalSet(time[idx], event[idx], horizon, tau)
        if es.case.sum() < 5 or es.control.sum() < 5:
            continue
        for k, r in risks.items():
            boots[k].append(es.scores(r[idx], thresholds[k], null_risk))

    def ci(values):
        v = np.asarray(values, float)
        v = v[~np.isnan(v)]
        return tuple(np.percentile(v, [2.5, 97.5])) if len(v) >= 50 else (np.nan, np.nan)

    rows = []
    for k in risks:
        for m in MAIN + SUPPLEMENT:
            lo, hi = ci([b[m] for b in boots[k]])
            rows.append({"model": k, "metric": m, "estimate": point[k][m], "ci_low": lo, "ci_high": hi})
        rows.append({"model": k, "metric": "cal_slope", "estimate": full.calibration_slope(risks[k]),
                     "ci_low": np.nan, "ci_high": np.nan})
    paired = []
    for b, a in pairs:
        for m in PAIRED:
            diff = [bb[m] - ba[m] for bb, ba in zip(boots[b], boots[a])]
            lo, hi = ci(diff)
            paired.append({"model_b": b, "model_a": a, "metric": m,
                           "difference": point[b][m] - point[a][m], "ci_low": lo, "ci_high": hi})
    info = {"n": int(len(time)), "n_known_12m": int(full.labelled.sum()),
            "observed_risk_12m": full.observed_risk}
    return rows, paired, info


def decision_curve(risk, time, event, horizon, thresholds):
    """Net benefit of treating patients whose predicted risk >= threshold.

    The observed risk among those patients is Kaplan-Meier, so censored patients count.
    NB = P(risk >= pt) * [KM risk in that group - (1 - KM risk in that group) * pt / (1 - pt)].
    """
    risk, time, event = np.asarray(risk, float), np.asarray(time, float), np.asarray(event, int)
    overall = km_risk(time, event, horizon)
    rows = []
    for pt in thresholds:
        odds = pt / (1 - pt)
        sel = risk >= pt
        if sel.any():
            r_sel = km_risk(time[sel], event[sel], horizon)
            nb = sel.mean() * (r_sel - (1 - r_sel) * odds)
        else:
            nb = 0.0
        rows.append({"threshold": pt, "net_benefit": nb, "treat_all": overall - (1 - overall) * odds})
    return rows
