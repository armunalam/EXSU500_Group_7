"""Learned preprocessing steps, to be fitted inside each training fold only.

Imputation values, scaling statistics and one-hot categories are learned from
data, so fitting them on the full dataset (or on the test set) leaks
information. Wrap this transformer in a sklearn Pipeline with the model so
cross-validation refits it on every training fold.

    from preprocessing import build_preprocessor
    pipe = Pipeline([("prep", build_preprocessor()), ("model", LogisticRegression())])
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age"]
CATEGORICAL = ["sex", "eor", "mgmt"]


def build_preprocessor(drop_reference=True):
    """Numeric: median impute + standardise. Categorical: missing -> 'unknown' level + one-hot.

    drop_reference=True drops one level per variable (needed for Cox / logistic
    regression to avoid collinearity); use False for tree models.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(drop="first" if drop_reference else None,
                                 handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ], verbose_feature_names_out=False)
