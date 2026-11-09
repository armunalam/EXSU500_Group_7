"""Step 4: declare the three evaluation scenarios and their splits BEFORE any modelling.

    A_upenn_to_ucsf : train on UPenn (tuned by CV), test once on UCSF   <- headline, as in the report
    B_ucsf_to_upenn : train on UCSF (tuned by CV), test once on UPenn   <- robustness check
    C_merged        : both cohorts pooled, random 70/15/15 train/val/test, stratified on
                      cohort x 12-month outcome (alive / dead / censored before 12 months)

In A and B the test cohort is never used for tuning or threshold choice. In C the validation
part is pooled with the training part for cross-validated tuning (see 05_train_evaluate.py).
The split file is committed-free (data/ is gitignored) but fully determined by SEED.

Usage:
    python src/04_make_splits.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DATA_PROCESSED, DATA_SPLITS, REPORTS, RESULTS_MODELLING, SEED, SPLIT_FRACTIONS


def strat_key(df):
    outcome = df.death_12m.map({0.0: "alive12", 1.0: "dead12"}).fillna("censored")
    return df.cohort + "_" + outcome


def main():
    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    RESULTS_MODELLING.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PROCESSED / "all_harmonised.csv")
    assert df.patient_id.is_unique, "patient appears twice"

    parts = []
    for scenario, source, target in [("A_upenn_to_ucsf", "upenn", "ucsf"), ("B_ucsf_to_upenn", "ucsf", "upenn")]:
        role = df.cohort.map({source: "train", target: "test"})
        parts.append(pd.DataFrame({"scenario": scenario, "patient_id": df.patient_id, "role": role}))

    _, f_val, f_test = SPLIT_FRACTIONS
    key = strat_key(df)
    trainval, test = train_test_split(df.index, test_size=f_test, stratify=key, random_state=SEED)
    train, val = train_test_split(trainval, test_size=f_val / (1 - f_test), stratify=key[trainval], random_state=SEED)
    role = pd.Series("", index=df.index)
    role[train], role[val], role[test] = "train", "val", "test"
    parts.append(pd.DataFrame({"scenario": "C_merged", "patient_id": df.patient_id, "role": role}))

    splits = pd.concat(parts, ignore_index=True)
    splits.to_csv(DATA_SPLITS / "splits.csv", index=False)

    # Declared-split summary for the manuscript, with outcome balance in every part.
    m = splits.merge(df, on="patient_id")
    summary = (m.groupby(["scenario", "role", "cohort"])
                 .agg(n=("patient_id", "size"),
                      n_labelled_12m=("death_12m", "count"),
                      n_died_12m=("death_12m", "sum"),
                      deaths=("event", "sum"))
                 .reset_index())
    summary["pct_died_12m_of_labelled"] = (100 * summary.n_died_12m / summary.n_labelled_12m).round(1)
    summary.to_csv(RESULTS_MODELLING / "split_summary.csv", index=False)
    print(summary.to_string(index=False))

    # The test part must never overlap with training or validation.
    for scenario, g in splits.groupby("scenario"):
        assert not set(g[g.role == "test"].patient_id) & set(g[g.role != "test"].patient_id), scenario
    print(f"\nWrote {DATA_SPLITS / 'splits.csv'}")


if __name__ == "__main__":
    main()
