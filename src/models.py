"""Model definitions and hyperparameter grids.

Every model outputs a RISK: its predicted probability of death within 12 months
(predict_proba[:, 1]). For logistic regression, random forest and the MLP this is the
probability of the "died within 12 months" class, learned from patients with a known
12-month outcome. For the Cox model it is 1 - S(12 months | patient) from the fitted
survival curve, learned from every patient including those censored early.

Models (Model A uses age, sex, EOR and MGMT):
    baseline      logistic regression on age only (the yardstick)
    contenders    L2 logistic regression, ridge Cox, random forest, small MLP
Model B is each contender plus MRI tumour volumes; it is only built when the volumes
file exists (see config.VOLUMES_FILE).
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from config import HORIZON_DAYS, SEED
from preprocessing import VOLUMES


class CoxPH(BaseEstimator, ClassifierMixin):
    """Ridge-penalised Cox proportional-hazards model (Breslow handling of tied times).

    fit(X, y) takes y = array [[time, event], ...] and uses every patient, censored or not.
    predict_proba returns P(death by `horizon`) = 1 - S0(horizon) ** exp(lp), with the Breslow
    baseline hazard, so it can be scored like the classifiers.
    """

    def __init__(self, alpha=0.01, horizon=HORIZON_DAYS):
        self.alpha = alpha
        self.horizon = horizon

    def fit(self, X, y):
        X = np.asarray(X, float)
        time, event = np.asarray(y)[:, 0].astype(float), np.asarray(y)[:, 1].astype(int)
        order = np.argsort(time, kind="stable")
        X, time, event = X[order], time[order], event[order]
        first = np.searchsorted(time, time, side="left")  # risk set of row i = rows first[i]..end
        n, is_event = len(time), event == 1

        def objective(beta):
            lp = X @ beta
            lp = lp - lp.max()  # a constant shift leaves the partial likelihood unchanged
            w = np.exp(lp)
            s0 = np.cumsum(w[::-1])[::-1][first]
            s1 = np.cumsum((w[:, None] * X)[::-1], axis=0)[::-1][first]
            loglik = (lp - np.log(s0))[is_event].sum()
            grad = (X - s1 / s0[:, None])[is_event].sum(axis=0)
            return -loglik / n + 0.5 * self.alpha * beta @ beta, -grad / n + self.alpha * beta

        self.coef_ = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x

        # Breslow baseline cumulative hazard evaluated at the horizon.
        w = np.exp(X @ self.coef_)
        s0 = np.cumsum(w[::-1])[::-1][first]
        event_times = np.unique(time[is_event])
        d = np.array([(is_event & (time == u)).sum() for u in event_times])
        s0_at = np.array([s0[np.searchsorted(time, u, side="left")] for u in event_times])
        cum_hazard = np.cumsum(d / s0_at)
        before = event_times <= self.horizon
        self.base_cum_hazard_ = cum_hazard[before][-1] if before.any() else 0.0
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return np.asarray(X, float) @ self.coef_

    def predict_proba(self, X):
        p = 1.0 - np.exp(-self.base_cum_hazard_ * np.exp(self.decision_function(X)))
        return np.column_stack([1 - p, p])


@dataclass
class ModelSpec:
    label: str
    estimator: Callable  # (**params) -> unfitted estimator
    grid: dict = field(default_factory=dict)
    tree: bool = False  # tree models get all one-hot levels, the rest drop a reference level
    survival: bool = False  # True: trained on (time, event) for every patient, not on the 12-month label
    preprocessor_kwargs: dict = field(default_factory=dict)
    model_set: str = "A"  # "A" clinical, "B" clinical + MRI volumes
    pair: str = None  # for Model B: the Model A model it is compared with


MODEL_A = {
    "age_only_logreg": ModelSpec("Logistic regression, age only (baseline)",
                                 lambda **p: LogisticRegression(max_iter=2000),
                                 preprocessor_kwargs={"numeric": ["age"], "categorical": []}),
    "logreg": ModelSpec("L2 logistic regression",
                        lambda **p: LogisticRegression(max_iter=2000, **p),
                        {"C": [0.01, 0.1, 1.0, 10.0]}),
    "cox_ph": ModelSpec("Ridge Cox", lambda **p: CoxPH(**p),
                        {"alpha": [0.001, 0.01, 0.1, 1.0]}, survival=True),
    "random_forest": ModelSpec("Random forest",
                               lambda **p: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1, **p),
                               {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 10, 20]}, tree=True),
    "mlp": ModelSpec("MLP (small neural network)",
                     lambda **p: MLPClassifier(max_iter=2000, random_state=SEED, **p),
                     {"hidden_layer_sizes": [(8,), (16, 8)], "alpha": [1e-3, 1e-2, 1e-1]}),
}
CONTENDERS = ["logreg", "cox_ph", "random_forest", "mlp"]


def model_b_specs():
    """Model B: each contender with the MRI volumes added to its predictors."""
    specs = {}
    for name in CONTENDERS:
        a = MODEL_A[name]
        specs[f"{name}_mri"] = ModelSpec(f"{a.label} + MRI volumes", a.estimator, a.grid, a.tree, a.survival,
                                         {**a.preprocessor_kwargs, "volumes": VOLUMES}, "B", pair=name)
    return specs


MODELS = {**MODEL_A, **model_b_specs()}
