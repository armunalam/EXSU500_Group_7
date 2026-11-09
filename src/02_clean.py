"""Step 2: clean each cohort separately (no harmonisation, nothing dropped by opinion).

What this script does, per cohort:
  1. Load every column as text and standardise missing-value tokens to NaN.
  2. Rename columns to snake_case and coerce numeric columns.
  3. Check identifiers and duplicates (exact rows, IDs, patients).
  4. Derive the survival outcome (time_days, event) from the raw columns.
  5. Apply the eligibility filters and log how many rows each one removes
     (cohort flow for the CONSORT-style figure).
  6. Run range / consistency checks and flag (not remove) statistical outliers.
  7. Write a column profile (missingness, cardinality, near-constant flags).

Every column of the raw file is kept in the cleaned output. Choosing which
variables become model predictors happens in 03_harmonise.py, with the
evidence for each choice written to results/preprocessing/.

Usage:
    python src/02_clean.py
"""
import numpy as np
import pandas as pd

from config import AGE_RANGE, DATA_INTERIM, DATA_RAW, DATASETS, HIGH_MISSING, NEAR_CONSTANT, REPORTS

# Tokens that mean "no value recorded". "Indeterminate" (MGMT) is NOT in this list:
# it is a real assay result and stays as its own level.
MISSING_TOKENS = ["", "NA", "N/A", "Not Available", "Not Applicable", "unknown", "Unknown"]


def load_raw(file):
    df = pd.read_csv(DATA_RAW / file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = df.apply(lambda s: s.str.strip())
    return df.replace(MISSING_TOKENS, np.nan)


class Flow:
    """Records each filtering step so the cohort flow can be reported."""

    def __init__(self, cohort, df):
        self.cohort = cohort
        self.rows = [{"cohort": cohort, "step": "raw file", "excluded": 0, "remaining": len(df)}]

    def apply(self, df, keep_mask, step):
        keep_mask = keep_mask.fillna(False).astype(bool)
        out = df[keep_mask]
        self.rows.append({"cohort": self.cohort, "step": step,
                          "excluded": int((~keep_mask).sum()), "remaining": len(out)})
        print(f"  {step:<60} -{int((~keep_mask).sum()):>4}  -> {len(out)}")
        return out


def check_duplicates(df, id_col, patient_col=None):
    checks = {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df[id_col].duplicated().sum()),
    }
    if patient_col:
        checks["rows_sharing_a_patient"] = int(df[patient_col].duplicated(keep=False).sum())
    return checks


def column_profile(df, cohort):
    rows = []
    for c in df.columns:
        s = df[c]
        n_miss = int(s.isna().sum())
        nonnull = s.dropna()
        top_share = nonnull.value_counts(normalize=True).iloc[0] if len(nonnull) else np.nan
        rows.append({
            "cohort": cohort,
            "column": c,
            "dtype": str(s.dtype),
            "n": len(s),
            "n_missing": n_miss,
            "pct_missing": round(100 * n_miss / len(s), 1),
            "n_unique": int(nonnull.nunique()),
            "top_value": nonnull.value_counts().index[0] if len(nonnull) else None,
            "top_value_pct": round(100 * top_share, 1) if len(nonnull) else None,
            "flag_high_missing": n_miss / len(s) > HIGH_MISSING,
            "flag_constant": nonnull.nunique() <= 1,
            "flag_near_constant": bool(len(nonnull)) and top_share > NEAR_CONSTANT,
        })
    return pd.DataFrame(rows)


def iqr_outliers(s):
    """Count values outside 1.5*IQR. Reported only; survival data are skewed by nature."""
    s = s.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    return int(((s < lo) | (s > hi)).sum()), round(lo, 1), round(hi, 1)


def range_checks(df, cohort):
    rows = []
    age = df["age"]
    rows.append({"cohort": cohort, "check": f"age outside {AGE_RANGE}",
                 "n_flagged": int(((age < AGE_RANGE[0]) | (age > AGE_RANGE[1])).sum())})
    rows.append({"cohort": cohort, "check": "time_days <= 0", "n_flagged": int((df["time_days"] <= 0).sum())})
    for col in ["age", "time_days"]:
        n, lo, hi = iqr_outliers(df[col])
        rows.append({"cohort": cohort, "check": f"{col} outside 1.5*IQR [{lo}, {hi}] (flag only)", "n_flagged": n})
    return rows


# --------------------------------------------------------------------------- UPenn
def clean_upenn():
    print("UPenn-GBM")
    df = load_raw(DATASETS["upenn"]["file"])
    df = df.rename(columns={
        "ID": "subject_id",
        "Gender": "sex",
        "Age_at_scan_years": "age",
        "Survival_from_surgery_days_UPDATED": "survival_days_deceased",
        "Survival_Status": "survival_status",
        "Survival_Censor": "censor_days",
        "IDH1": "idh",
        "MGMT": "mgmt",
        "KPS": "kps",
        "GTR_over90percent": "gtr_over90",
        "Time_since_baseline_preop": "days_since_baseline_scan",
        "PsP_TP_score": "psp_tp_score",
    })
    for c in ["age", "survival_days_deceased", "censor_days", "kps", "days_since_baseline_scan", "psp_tp_score"]:
        df[c] = pd.to_numeric(df[c], errors="raise")

    # IDs look like UPENN-GBM-00036_11: patient number + timepoint (11 = baseline pre-op,
    # 21 = follow-up scan of the same patient).
    df["patient_id"] = df["subject_id"].str.rsplit("_", n=1).str[0]
    df["timepoint"] = df["subject_id"].str.rsplit("_", n=1).str[1]
    dup = check_duplicates(df, "subject_id", "patient_id")

    # Evidence that "_21" rows are repeat scans, not new patients.
    tp = df.groupby("timepoint").agg(
        rows=("subject_id", "size"),
        days_since_baseline_scan_gt0=("days_since_baseline_scan", lambda s: int((s > 0).sum())),
        psp_score_recorded=("psp_tp_score", lambda s: int(s.notna().sum())),
        gtr_recorded=("gtr_over90", lambda s: int(s.notna().sum())),
    ).reset_index()
    baseline_ids = set(df.loc[df.timepoint == "11", "patient_id"])
    tp["patients_also_having_baseline_row"] = [
        int(df[(df.timepoint == t)].patient_id.isin(baseline_ids).sum()) for t in tp.timepoint
    ]
    # For patients with both rows, the survival clock restarts on the "_21" row
    # (shorter time from a later, repeat surgery), so "_21" rows describe recurrent disease.
    paired = df[df.patient_id.isin(baseline_ids) & df.patient_id.duplicated(keep=False)]
    wide = paired.pivot(index="patient_id", columns="timepoint", values="survival_days_deceased")
    tp["paired_median_survival_days"] = [wide[t].median() for t in tp.timepoint]
    tp["paired_pct_shorter_than_baseline_row"] = [
        np.nan if t == "11" else round(100 * (wide[t] < wide["11"]).mean(), 1) for t in tp.timepoint
    ]
    tp.insert(0, "cohort", "upenn")
    print(tp.to_string(index=False), "\n")

    # Outcome. Survival_Status decides which column holds the time:
    #   Deceased                          -> survival_days_deceased, event = 1
    #   Alive / Lost to Follow-up         -> censor_days (last contact), event = 0
    #   Deceased - uncertain date of death -> death date unknown, so censored at
    #                                         last known alive (censor_days), event = 0
    status_time = pd.crosstab(df.survival_status,
                              [df.survival_days_deceased.notna().rename("has_death_days"),
                               df.censor_days.notna().rename("has_censor_days")])
    print(status_time.to_string(), "\n")
    deceased = df.survival_status.eq("Deceased")
    df["event"] = np.where(deceased, 1, np.where(df.survival_status.notna(), 0, np.nan))
    df["time_days"] = np.where(deceased, df.survival_days_deceased, df.censor_days)
    df["time_origin"] = "surgery"

    flow = Flow("upenn", df)
    # Drops 41 repeat rows of patients already included, and 19 patients seen only at a
    # repeat (recurrence) surgery, whose survival is timed from that later operation.
    df = flow.apply(df, df.timepoint.eq("11"),
                    "keep baseline pre-op row (drop recurrence-surgery '_21' rows)")
    df = flow.apply(df, ~df.idh.eq("Mutated"), "exclude IDH-mutant (not glioblastoma under WHO 2021)")
    # "NOS/NEC" = IDH not tested / not classifiable. Without a confirmed wildtype result the
    # diagnosis is not glioblastoma under WHO 2021, so these patients are excluded (as in the midterm report).
    df = flow.apply(df, df.idh.eq("Wildtype"), "exclude IDH never tested (NOS/NEC)")
    df = flow.apply(df, df.time_days.notna() & df.event.notna(), "exclude missing survival time or status")
    df = flow.apply(df, df.time_days > 0, "exclude non-positive survival time")
    df["idh_tested"] = True
    return df, flow.rows, dup, tp, status_time


# --------------------------------------------------------------------------- UCSF
def clean_ucsf():
    print("UCSF-PDGM")
    df = load_raw(DATASETS["ucsf"]["file"])
    df = df.rename(columns={
        "ID": "subject_id",
        "Sex": "sex",
        "Age at MRI": "age",
        "WHO CNS Grade": "who_grade",
        "Final pathologic diagnosis (WHO 2021)": "diagnosis",
        "MGMT status": "mgmt",
        "MGMT index": "mgmt_index",
        "1p/19q": "codeletion_1p19q",
        "IDH": "idh",
        "1-dead 0-alive": "event",
        "OS": "time_days",
        "EOR": "eor",
        "Biopsy prior to imaging": "biopsy_prior_to_imaging",
        "BraTS21 ID": "brats21_id",
        "BraTS21 Segmentation Cohort": "brats21_seg_cohort",
        "BraTS21 MGMT Cohort": "brats21_mgmt_cohort",
    })
    for c in ["age", "who_grade", "mgmt_index", "event", "time_days"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    # Six IDs like "UCSF-PDGM-0429_FU003d" are follow-up exams of patients who already have a
    # baseline row "UCSF-PDGM-429" (identical age, outcome, OS and EOR). Build the patient ID from the
    # patient number, zero-padded to 3 digits so it still matches the TCIA IDs (UCSF-PDGM-004).
    df["patient_id"] = "UCSF-PDGM-" + df["subject_id"].str.extract(r"UCSF-PDGM-0*(\d+)")[0].str.zfill(3)
    df["is_followup"] = df["subject_id"].str.contains("_FU")
    assert df.loc[df.is_followup, "patient_id"].isin(df.loc[~df.is_followup, "subject_id"]).all(), \
        "follow-up row without a baseline row"
    df["time_origin"] = "diagnosis"  # per glossary: "Overall survival in days from initial diagnosis"
    dup = check_duplicates(df, "subject_id", "patient_id")

    flow = Flow("ucsf", df)
    df = flow.apply(df, ~df.is_followup, "drop follow-up exam rows ('_FU') of patients already included")
    df = flow.apply(df, df.diagnosis.eq("Glioblastoma, IDH-wildtype"),
                    "keep 'Glioblastoma, IDH-wildtype' (drop grade 2-3 / IDH-mutant tumours)")
    df = flow.apply(df, df.time_days.notna() & df.event.notna(), "exclude missing survival time or status")
    df = flow.apply(df, df.time_days > 0, "exclude non-positive survival time")
    df["idh_tested"] = df.idh.notna()
    return df, flow.rows, dup


def main():
    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    upenn, flow_u, dup_u, timepoints, status_time = clean_upenn()
    ucsf, flow_c, dup_c = clean_ucsf()

    # Consistency checks that should never fail after cleaning.
    for name, df in [("upenn", upenn), ("ucsf", ucsf)]:
        assert df.patient_id.is_unique, f"{name}: more than one row per patient"
        assert set(df.event.unique()) <= {0, 1}, f"{name}: event not binary"
        assert df.sex.isin(["M", "F"]).all(), f"{name}: unexpected sex codes"

    upenn.to_csv(DATA_INTERIM / "upenn_clean.csv", index=False)
    ucsf.to_csv(DATA_INTERIM / "ucsf_clean.csv", index=False)

    pd.DataFrame(flow_u + flow_c).to_csv(REPORTS / "cohort_flow.csv", index=False)
    timepoints.to_csv(REPORTS / "upenn_timepoint_analysis.csv", index=False)
    status_time.to_csv(REPORTS / "upenn_survival_status_vs_time_columns.csv")
    pd.DataFrame([{"cohort": "upenn", **dup_u}, {"cohort": "ucsf", **dup_c}]).to_csv(
        REPORTS / "duplicate_checks.csv", index=False)
    pd.concat([column_profile(upenn, "upenn"), column_profile(ucsf, "ucsf")]).to_csv(
        REPORTS / "column_profile_clean.csv", index=False)
    pd.DataFrame(range_checks(upenn, "upenn") + range_checks(ucsf, "ucsf")).to_csv(
        REPORTS / "range_checks.csv", index=False)

    print(f"\nWrote {DATA_INTERIM / 'upenn_clean.csv'} ({len(upenn)} rows), "
          f"{DATA_INTERIM / 'ucsf_clean.csv'} ({len(ucsf)} rows)")
    print(f"Reports in {REPORTS}")


if __name__ == "__main__":
    main()
