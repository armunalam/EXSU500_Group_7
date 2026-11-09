"""Model definitions and hyperparameter grids.

Every model is a sklearn-style estimator with predict_proba returning P(death within 12 months),
so all of them go through the same preprocessing, tuning and evaluation code. Two estimators are
written here because scikit-learn has no equivalent: a ridge-penalised Cox model and a tiny
tabular transformer.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from config import HORIZON_DAYS, SEED


class CoxPH(BaseEstimator, ClassifierMixin):
    """Ridge-penalised Cox proportional-hazards model (Breslow handling of tied times).

    fit(X, y) takes y = array [[time, event], ...] and uses every patient, censored or not.
    predict_proba returns P(death by `horizon`) = 1 - S0(horizon) ** exp(lp), with the Breslow
    baseline hazard, so it can be scored like the binary classifiers.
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


class _TabTransformer(nn.Module):
    def __init__(self, n_features, d_model, n_heads, n_layers, dropout):
        super().__init__()
        # Feature tokenizer: each input column becomes one token  x_j * w_j + b_j.
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        tokens = x.unsqueeze(-1) * self.weight + self.bias
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)


class TinyTransformer(BaseEstimator, ClassifierMixin):
    """Small feature-token transformer for tabular data (CLS token -> logit).

    Trained with AdamW; 15% of the training data is held out inside fit() for early stopping,
    so the outer validation / test data are never seen.
    """

    def __init__(self, d_model=16, n_heads=2, n_layers=1, dropout=0.1, lr=1e-3, weight_decay=1e-2,
                 epochs=100, batch_size=64, patience=12, random_state=SEED):
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def fit(self, X, y):
        torch.set_num_threads(1)
        torch.manual_seed(self.random_state)
        X, y = np.asarray(X, np.float32), np.asarray(y, np.float32)
        Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=self.random_state)
        Xt, Xv, yt, yv = map(torch.tensor, (Xt, Xv, yt, yv))
        self.net_ = _TabTransformer(X.shape[1], self.d_model, self.n_heads, self.n_layers, self.dropout)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.random_state)
        best, best_state, wait = np.inf, None, 0
        for _ in range(self.epochs):
            self.net_.train()
            perm = torch.randperm(len(Xt), generator=gen)
            for i in range(0, len(Xt), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss_fn(self.net_(Xt[b]), yt[b]).backward()
                opt.step()
            self.net_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net_(Xv), yv).item()
            if val_loss < best - 1e-4:
                best, wait = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net_.load_state_dict(best_state)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        self.net_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.tensor(np.asarray(X, np.float32)))).numpy()
        return np.column_stack([1 - p, p])


@dataclass
class ModelSpec:
    label: str
    estimator: Callable  # (**params) -> unfitted estimator
    grid: dict = field(default_factory=dict)
    tree: bool = False  # tree models get all one-hot levels, the rest drop a reference level
    survival: bool = False  # True: trained on (time, event) for every patient, not on the binary label
    fixed_threshold: float = None  # None: Youden's J on out-of-fold predictions
    preprocessor_kwargs: dict = field(default_factory=dict)


MODELS = {
    "majority_class": ModelSpec("Majority class", lambda **p: DummyClassifier(strategy="prior"),
                                fixed_threshold=0.5),
    "age_only_logreg": ModelSpec("Logistic regression (age only)",
                                 lambda **p: LogisticRegression(max_iter=2000),
                                 preprocessor_kwargs={"numeric": ["age"], "categorical": []}),
    "logreg": ModelSpec("Logistic regression",
                        lambda **p: LogisticRegression(max_iter=2000, **p),
                        {"C": [0.01, 0.1, 1.0, 10.0]}),
    "cox_ph": ModelSpec("Cox proportional hazards", lambda **p: CoxPH(**p),
                        {"alpha": [0.001, 0.01, 0.1, 1.0]}, survival=True),
    "decision_tree": ModelSpec("Decision tree",
                               lambda **p: DecisionTreeClassifier(random_state=SEED, **p),
                               {"max_depth": [2, 3, 4, 5], "min_samples_leaf": [5, 10, 20, 40]}, tree=True),
    "random_forest": ModelSpec("Random forest",
                               lambda **p: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1, **p),
                               {"max_depth": [3, 5, 8], "min_samples_leaf": [5, 10, 20]}, tree=True),
    "gradient_boosting": ModelSpec("Gradient boosting",
                                   lambda **p: HistGradientBoostingClassifier(
                                       l2_regularization=1.0, min_samples_leaf=20, early_stopping=False,
                                       random_state=SEED, **p),
                                   {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [50, 150]},
                                   tree=True),
    "svm": ModelSpec("SVM (RBF)",
                     lambda **p: SVC(kernel="rbf", probability=True, random_state=SEED, **p),
                     {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.1]}),
    "mlp": ModelSpec("Neural network (MLP)",
                     lambda **p: MLPClassifier(max_iter=2000, random_state=SEED, **p),
                     {"hidden_layer_sizes": [(8,), (16, 8)], "alpha": [1e-3, 1e-2, 1e-1]}),
    "transformer": ModelSpec("Small transformer",
                             lambda **p: TinyTransformer(**p),
                             {"n_layers": [1, 2], "weight_decay": [1e-3, 1e-2]}),
}
