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
PREDICTORS = NUMERIC + CATEGORICAL

# Levels are fixed (not learned) so the columns are identical whichever cohort the
# model is trained on. The first level is the reference when drop_reference=True.
# A level absent from the training cohort gives an all-zero column, so unseen
# "unknown" values are scored like the reference level (a known limitation when
# training on UCSF, where EOR and MGMT are almost never missing).
LEVELS = {
    "sex": ["F", "M"],
    "eor": ["GTR", "non-GTR", "unknown"],
    "mgmt": ["unmethylated", "methylated", "unknown"],
}


def build_preprocessor(drop_reference=True, numeric=NUMERIC, categorical=CATEGORICAL):
    """Numeric: median impute + standardise. Categorical: missing -> 'unknown' level + one-hot.

    drop_reference=True drops the first level of each variable (needed for Cox /
    logistic regression to avoid collinearity); use False for tree models.
    """
    steps = []
    if numeric:
        steps.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), list(numeric)))
    if categorical:
        steps.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(categories=[LEVELS[c] for c in categorical],
                                     drop="first" if drop_reference else None,
                                     handle_unknown="ignore", sparse_output=False)),
        ]), list(categorical)))
    return ColumnTransformer(steps, verbose_feature_names_out=False)
