"""Step 3: map both cleaned cohorts onto one shared schema and choose predictors.

Shared schema (one row per patient):
    patient_id, cohort, age, sex, eor, eor_detail, mgmt, time_days, event,
    time_origin, death_12m

Predictor choice follows a rule stated before looking at outcomes:
    A variable becomes a model predictor only if
      (a) it is recorded in BOTH cohorts (otherwise the model cannot be
          applied to the external test set), and
      (b) it is not mostly missing in the development cohort (UPenn), unless
          "not tested" is a clinically meaningful category of its own.
Every candidate variable, kept or not, is listed in
results/preprocessing/variable_decisions.csv with the numbers behind the
decision. Excluded variables stay in data/interim/ for descriptive use.

Only fixed, rule-based recoding happens here. Anything learned from data
(imputation values, scaling, one-hot categories) lives in preprocessing.py
and must be fitted inside the training folds, never on the whole dataset.

Usage:
    python src/03_harmonise.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_INTERIM, DATA_PROCESSED, HIGH_MISSING, HORIZON_DAYS, REPORTS

SCHEMA = ["patient_id", "cohort", "age", "sex", "eor", "eor_detail", "mgmt",
          "time_days", "event", "time_origin", "death_12m"]
PREDICTORS = ["age", "sex", "eor", "mgmt"]


# ----------------------------------------------------------------- recoding maps
UPENN_MGMT = {"Methylated": "methylated", "Unmethylated": "unmethylated", "Indeterminate": np.nan}
UCSF_MGMT = {"positive": "methylated", "negative": "unmethylated", "indeterminate": np.nan}
# EOR: UPenn only records ">90% resected (Y/N)"; UCSF records GTR / STR / biopsy.
# The only definition both share is "gross-total vs not".
UPENN_EOR = {"Y": "GTR", "N": "non-GTR"}
UCSF_EOR = {"GTR": "GTR", "STR": "non-GTR", "biopsy": "non-GTR"}


def death_within(time, event, horizon=HORIZON_DAYS):
    """1 = died by horizon, 0 = known alive at horizon, NaN = censored before horizon."""
    out = pd.Series(np.nan, index=time.index)
    out[(event == 1) & (time <= horizon)] = 1
    out[time > horizon] = 0
    return out


def harmonise_upenn(df):
    return pd.DataFrame({
        "patient_id": df.patient_id,
        "cohort": "upenn",
        "age": df.age,
        "sex": df.sex,
        "eor": df.gtr_over90.map(UPENN_EOR),
        "eor_detail": df.gtr_over90.map({"Y": ">90% resected", "N": "<=90% resected"}),
        "mgmt": df.mgmt.map(UPENN_MGMT),
        "time_days": df.time_days,
        "event": df.event.astype(int),
        "time_origin": df.time_origin,
        "death_12m": death_within(df.time_days, df.event),
    })


def harmonise_ucsf(df):
    return pd.DataFrame({
        "patient_id": df.patient_id,
        "cohort": "ucsf",
        "age": df.age,
        "sex": df.sex,
        "eor": df.eor.map(UCSF_EOR),
        "eor_detail": df.eor,
        "mgmt": df.mgmt.map(UCSF_MGMT),
        "time_days": df.time_days,
        "event": df.event.astype(int),
        "time_origin": df.time_origin,
        "death_12m": death_within(df.time_days, df.event),
    })


# ----------------------------------------------------------------- analyses
def pct_missing(s):
    return round(100 * s.isna().mean(), 1)


def variable_decisions(up, uc):
    """Apply the predictor rule to every candidate variable and record the evidence."""
    candidates = [
        # name, UPenn column (or None), UCSF column (or None), meaningful 'not tested' category?
        ("age", "age", "age", False),
        ("sex", "sex", "sex", False),
        ("extent of resection", "gtr_over90", "eor", False),
        ("MGMT status", "mgmt", "mgmt", True),
        ("KPS", "kps", None, False),
        ("IDH status", "idh", "idh", False),
        ("MGMT index (0-17)", None, "mgmt_index", False),
        ("1p/19q codeletion", None, "codeletion_1p19q", False),
        ("biopsy before imaging", None, "biopsy_prior_to_imaging", False),
        ("WHO grade", None, "who_grade", False),
        ("PsP/TP score (follow-up scans)", "psp_tp_score", None, False),
        ("days since baseline scan", "days_since_baseline_scan", None, False),
    ]
    rows = []
    for name, cu, cc, nt_ok in candidates:
        miss_u = pct_missing(up[cu]) if cu else 100.0
        miss_c = pct_missing(uc[cc]) if cc else 100.0
        # Collect every criterion the variable fails, not just the first one.
        problems = []
        for cohort, frame, col in [("UPenn", up, cu), ("UCSF", uc, cc)]:
            if col is None:
                problems.append(f"not recorded in {cohort}")
            elif frame[col].nunique() <= 1 and frame[col].notna().any():
                problems.append(f"single value in {cohort} after filtering ({frame[col].dropna().iloc[0]})")
        if cu is not None and miss_u > 100 * HIGH_MISSING:
            if nt_ok:
                note = f"{miss_u}% missing in UPenn, kept because 'not tested' is a real clinical state (own category)"
            else:
                problems.append(f"{miss_u}% missing in UPenn (> {100 * HIGH_MISSING:.0f}%)")
        else:
            note = "recorded in both cohorts with acceptable missingness"
        decision = "exclude" if problems else "include"
        reason = "; ".join(problems) if problems else note
        rows.append({"variable": name, "upenn_column": cu, "ucsf_column": cc,
                     "upenn_pct_missing": miss_u, "ucsf_pct_missing": miss_c,
                     "decision": decision, "reason": reason})
    return pd.DataFrame(rows)


def missingness_vs_outcome(df, cols, cohort):
    """Is missingness informative? Compare outcome between patients with and without a value."""
    rows = []
    for c in cols:
        for missing, g in df.groupby(df[c].isna()):
            ev = g.death_12m.dropna()
            rows.append({"cohort": cohort, "variable": c, "value_missing": bool(missing), "n": len(g),
                         "median_time_days": g.time_days.median(),
                         "pct_died_12m_of_evaluable": round(100 * ev.mean(), 1) if len(ev) else np.nan})
    return rows


def table1(df):
    """Baseline characteristics by cohort (for the midterm data section)."""
    rows = []

    def add(var, level, fn):
        r = {"variable": var, "level": level}
        for c, g in df.groupby("cohort"):
            r[c] = fn(g)
        rows.append(r)

    add("patients", "", lambda g: f"{len(g)}")
    add("age, years", "mean (SD)", lambda g: f"{g.age.mean():.1f} ({g.age.std():.1f})")
    add("age, years", "median [IQR]",
        lambda g: f"{g.age.median():.0f} [{g.age.quantile(.25):.0f}-{g.age.quantile(.75):.0f}]")
    for var in ["sex", "eor", "eor_detail", "mgmt"]:
        levels = df[var].fillna("missing").unique()
        for lv in sorted(levels, key=str):
            add(var, lv, lambda g, v=var, l=lv: f"{(g[v].fillna('missing') == l).sum()} "
                                                f"({100 * (g[v].fillna('missing') == l).mean():.1f}%)")
    add("deaths (events)", "n (%)", lambda g: f"{g.event.sum()} ({100 * g.event.mean():.1f}%)")
    add("survival time origin", "", lambda g: g.time_origin.iloc[0])
    add("observed time, days", "median [IQR]",
        lambda g: f"{g.time_days.median():.0f} [{g.time_days.quantile(.25):.0f}-{g.time_days.quantile(.75):.0f}]")
    add("KM median survival, days", "", lambda g: f"{km_median(g.time_days, g.event):.0f}")
    add("death within 12 months", "n / evaluable (%)",
        lambda g: f"{int(g.death_12m.sum())} / {g.death_12m.notna().sum()} ({100 * g.death_12m.mean():.1f}%)")
    add("censored before 12 months", "n (not evaluable for binary label)", lambda g: f"{g.death_12m.isna().sum()}")
    return pd.DataFrame(rows)


def kaplan_meier(time, event):
    """Plain Kaplan-Meier estimator; returns step times and survival probabilities."""
    order = np.argsort(time.values)
    t, e = time.values[order], event.values[order]
    times, surv, s = [0.0], [1.0], 1.0
    for u in np.unique(t[e == 1]):
        at_risk = (t >= u).sum()
        deaths = ((t == u) & (e == 1)).sum()
        s *= 1 - deaths / at_risk
        times.append(u)
        surv.append(s)
    return np.array(times), np.array(surv)


def km_median(time, event):
    t, s = kaplan_meier(time, event)
    below = np.where(s <= 0.5)[0]
    return t[below[0]] if len(below) else np.nan


def figures(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for c, g in df.groupby("cohort"):
        t, s = kaplan_meier(g.time_days / 30.44, g.event)
        axes[0].step(t, s, where="post", label=f"{c} (n={len(g)})")
        axes[2].hist(g.age, bins=20, alpha=0.5, label=c)
    axes[0].set(title="Overall survival by cohort", xlabel="months", ylabel="survival probability", xlim=(0, 60))
    axes[0].axvline(12, ls=":", c="grey")
    for lv, g in df[df.cohort == "upenn"].groupby(df.mgmt.fillna("unknown")):
        t, s = kaplan_meier(g.time_days / 30.44, g.event)
        axes[1].step(t, s, where="post", label=f"{lv} (n={len(g)})")
    axes[1].set(title="UPenn survival by MGMT status", xlabel="months", xlim=(0, 60))
    axes[2].set(title="Age distribution", xlabel="age (years)", ylabel="patients")
    for ax in axes:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "km_and_age.png", dpi=150)

    miss = df.groupby("cohort")[PREDICTORS].apply(lambda g: 100 * g.isna().mean()).T
    ax = miss.plot.barh(figsize=(6, 3), title="Missing values in predictors (%)")
    ax.set_xlabel("% missing")
    ax.figure.tight_layout()
    ax.figure.savefig(REPORTS / "predictor_missingness.png", dpi=150)


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    up = pd.read_csv(DATA_INTERIM / "upenn_clean.csv")
    uc = pd.read_csv(DATA_INTERIM / "ucsf_clean.csv")

    decisions = variable_decisions(up, uc)
    decisions.to_csv(REPORTS / "variable_decisions.csv", index=False)
    print(decisions[["variable", "upenn_pct_missing", "ucsf_pct_missing", "decision", "reason"]].to_string(index=False))
    assert sorted(decisions.query("decision == 'include'").variable) == \
        sorted(["age", "sex", "extent of resection", "MGMT status"]), "predictor set changed; update PREDICTORS"

    # Every raw level must be mapped (or deliberately set to NaN); an unmapped level is a bug.
    for name, s, m in [("upenn mgmt", up.mgmt, UPENN_MGMT), ("ucsf mgmt", uc.mgmt, UCSF_MGMT),
                       ("upenn eor", up.gtr_over90, UPENN_EOR), ("ucsf eor", uc.eor, UCSF_EOR)]:
        unmapped = set(s.dropna().unique()) - set(m)
        assert not unmapped, f"{name}: unmapped levels {unmapped}"

    h_up, h_uc = harmonise_upenn(up), harmonise_ucsf(uc)
    both = pd.concat([h_up, h_uc], ignore_index=True)[SCHEMA]

    # Recoding audit: raw level -> harmonised level, with counts.
    def audit(cohort, variable, raw, new):
        pairs = pd.DataFrame({"raw": raw.fillna("<missing>").values, "harmonised": new.fillna("<missing>").values})
        return pairs.value_counts().rename("n").reset_index().assign(cohort=cohort, variable=variable)

    pd.concat([
        audit("upenn", "mgmt", up.mgmt, h_up.mgmt), audit("ucsf", "mgmt", uc.mgmt, h_uc.mgmt),
        audit("upenn", "eor", up.gtr_over90, h_up.eor), audit("ucsf", "eor", uc.eor, h_uc.eor),
    ])[["cohort", "variable", "raw", "harmonised", "n"]].to_csv(REPORTS / "recoding_audit.csv", index=False)

    # Missingness analyses on the development cohort, including variables excluded above,
    # so the effect of dropping them can be judged.
    up_aug = h_up.assign(kps=up.kps.values)
    mvo = missingness_vs_outcome(up_aug, ["mgmt", "eor", "kps"], "upenn") + \
        missingness_vs_outcome(h_uc, ["mgmt", "eor"], "ucsf")
    pd.DataFrame(mvo).to_csv(REPORTS / "missingness_vs_outcome.csv", index=False)

    t1 = table1(both)
    t1.to_csv(REPORTS / "table1.csv", index=False)
    print("\n" + t1.to_string(index=False))

    h_up[SCHEMA].to_csv(DATA_PROCESSED / "dev_upenn.csv", index=False)
    h_uc[SCHEMA].to_csv(DATA_PROCESSED / "external_ucsf.csv", index=False)
    both.to_csv(DATA_PROCESSED / "all_harmonised.csv", index=False)
    figures(both)
    print(f"\nWrote {DATA_PROCESSED}/dev_upenn.csv ({len(h_up)}), external_ucsf.csv ({len(h_uc)})")
    print(f"Reports and figures in {REPORTS}")


if __name__ == "__main__":
    main()
