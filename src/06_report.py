"""Step 6: turn results/modelling/*.csv into the comparison tables and figures for the manuscript.

Tables (CSV + Markdown in results/modelling/):
    table_auc.*         ROC-AUC [95% CI], models x scenarios        (main comparison)
    table_<metric>.*    the same layout for the other metrics
    table_gap.*         optimism gap: merged-split AUC minus cross-site AUC (point estimates)
Figures: fig_auc_forest.png, fig_roc.png, fig_calibration.png, fig_logreg_odds_ratios.png

Usage:
    python src/06_report.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from config import RESULTS_MODELLING as R
from models import MODELS

COLUMNS = [  # (scenario, test_subset, column title)
    ("A_upenn_to_ucsf", "all", "A: UPenn → UCSF"),
    ("B_ucsf_to_upenn", "all", "B: UCSF → UPenn"),
    ("C_merged", "all", "C: merged split"),
    ("C_merged", "upenn part only", "C, UPenn patients"),
    ("C_merged", "ucsf part only", "C, UCSF patients"),
]
TABLE_METRICS = {"roc_auc": "ROC-AUC", "auprc": "AUPRC", "accuracy": "Accuracy", "f1": "F1-score",
                 "sensitivity": "Sensitivity", "specificity": "Specificity", "brier": "Brier score",
                 "c_index": "C-index", "calibration_slope": "Calibration slope"}
ORDER = list(MODELS)


def fmt(row, ci=True):
    if row is None or pd.isna(row.estimate):
        return "–"
    if not ci or pd.isna(row.ci_low):
        return f"{row.estimate:.2f}"
    return f"{row.estimate:.2f} ({row.ci_low:.2f}–{row.ci_high:.2f})"


def make_table(m, metric, columns):
    out = pd.DataFrame(index=[MODELS[k].label for k in ORDER if k in set(m.model)])
    for scen, subset, title in columns:
        sub = m[(m.scenario == scen) & (m.test_subset == subset) & (m.metric == metric)].set_index("model")
        out[title] = [fmt(sub.loc[k] if k in sub.index else None) for k in ORDER if k in set(m.model)]
    return out


def to_markdown(df, title, note=""):
    cols = ["Model"] + list(df.columns)
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([idx] + list(r)) + " |" for idx, r in df.iterrows()]
    return "\n".join(lines) + (f"\n\n{note}" if note else "") + "\n"


def sample_sizes(m, columns):
    info = m.drop_duplicates(["scenario", "test_subset"]).set_index(["scenario", "test_subset"])
    return "Test sets: " + "; ".join(
        f"{title} n={int(info.loc[(s, sub), 'n_test'])} ({int(info.loc[(s, sub), 'n_labelled'])} with 12-month label, "
        f"{100 * info.loc[(s, sub), 'prevalence_12m']:.0f}% died)"
        for s, sub, title in columns if (s, sub) in info.index)


def main():
    m = pd.read_csv(R / "metrics_long.csv")
    preds = pd.read_csv(R / "test_predictions.csv")
    cv = pd.read_csv(R / "cv_summary.csv")
    present = [(s, sub, t) for s, sub, t in COLUMNS if ((m.scenario == s) & (m.test_subset == sub)).any()]
    note = "Values are point estimates with 95% bootstrap CIs (1,000 resamples of the test set). " + \
        sample_sizes(m, present)

    md = []
    for metric, title in TABLE_METRICS.items():
        t = make_table(m, metric, present)
        t.to_csv(R / f"table_{'auc' if metric == 'roc_auc' else metric}.csv")
        md.append(to_markdown(t, title, note if metric == "roc_auc" else ""))
    (R / "tables.md").write_text("\n".join(md))

    # Optimism gap: how much does the merged random split overstate cross-site performance?
    auc = m[(m.metric == "roc_auc")]
    pick = lambda s, sub: auc[(auc.scenario == s) & (auc.test_subset == sub)].set_index("model").estimate
    cv_auc = cv.pivot(index="model", columns="scenario", values="cv_oof_auc")
    gap = pd.DataFrame({
        "AUC merged test": pick("C_merged", "all"),
        "AUC merged CV (train)": cv_auc["C_merged"],
        "AUC A (UPenn→UCSF)": pick("A_upenn_to_ucsf", "all"),
        "AUC A CV (train)": cv_auc["A_upenn_to_ucsf"],
        "AUC B (UCSF→UPenn)": pick("B_ucsf_to_upenn", "all"),
        "AUC B CV (train)": cv_auc["B_ucsf_to_upenn"],
    })
    gap["A: CV − external"] = gap["AUC A CV (train)"] - gap["AUC A (UPenn→UCSF)"]
    gap["B: CV − external"] = gap["AUC B CV (train)"] - gap["AUC B (UCSF→UPenn)"]
    gap["C: CV − merged test"] = gap["AUC merged CV (train)"] - gap["AUC merged test"]
    gap.index = [MODELS[k].label for k in gap.index]
    gap = gap.loc[[MODELS[k].label for k in ORDER if MODELS[k].label in gap.index]].round(3)
    gap.to_csv(R / "table_gap.csv")
    (R / "tables.md").write_text("\n".join(md) + "\n" + to_markdown(
        gap.astype(str), "Internal (cross-validated) vs held-out ROC-AUC",
        "CV AUC = pooled out-of-fold AUC on the training data of each scenario (the winning hyperparameters, so slightly "
        "optimistic). A positive difference means the training-data estimate overstated test performance."))

    # ---- Figure 1: AUC with CIs, one panel per scenario
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (scen, subset, title) in zip(axes, present):
        sub = auc[(auc.scenario == scen) & (auc.test_subset == subset)].set_index("model")
        keys = [k for k in ORDER if k in sub.index][::-1]
        e = sub.loc[keys]
        ax.errorbar(e.estimate, range(len(keys)), xerr=[e.estimate - e.ci_low, e.ci_high - e.estimate],
                    fmt="o", color="#1b5e6b", ecolor="#8fb3ba", capsize=2)
        ax.axvline(0.5, ls=":", c="grey")
        ax.set_yticks(range(len(keys)), [MODELS[k].label for k in keys])
        ax.set(title=title, xlabel="ROC-AUC (95% CI)", xlim=(0.35, 0.95))
    fig.tight_layout()
    fig.savefig(R / "fig_auc_forest.png", dpi=150)

    # ---- Figure 2: ROC curves for a few key models
    show = [k for k in ["logreg", "cox_ph", "random_forest", "gradient_boosting", "transformer"] if k in set(preds.model)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, scen in zip(axes, ["A_upenn_to_ucsf", "B_ucsf_to_upenn", "C_merged"]):
        for k in show:
            d = preds[(preds.scenario == scen) & (preds.model == k) & preds.death_12m.notna()]
            fpr, tpr, _ = roc_curve(d.death_12m, d.p_death_12m)
            ax.plot(fpr, tpr, label=MODELS[k].label)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(title=scen.replace("_", " "), xlabel="1 − specificity", ylabel="sensitivity")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_roc.png", dpi=150)

    # ---- Figure 3: calibration (reliability) curves, 12-month death
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, scen in zip(axes, ["A_upenn_to_ucsf", "B_ucsf_to_upenn", "C_merged"]):
        for k in [x for x in ["logreg", "cox_ph", "gradient_boosting"] if x in set(preds.model)]:
            d = preds[(preds.scenario == scen) & (preds.model == k) & preds.death_12m.notna()]
            frac, mean_p = calibration_curve(d.death_12m, d.p_death_12m, n_bins=5, strategy="quantile")
            ax.plot(mean_p, frac, "o-", label=MODELS[k].label)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(title=scen.replace("_", " "), xlabel="predicted P(death ≤ 12 mo)", ylabel="observed fraction")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_calibration.png", dpi=150)

    # ---- Figure 4: logistic-regression odds ratios per scenario (interpretability)
    coefs = pd.read_csv(R / "coefficients.csv")
    lr = coefs[coefs.model == "logreg"]
    if len(lr):
        feats = list(lr.feature.unique())
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for i, (scen, g) in enumerate(lr.groupby("scenario")):
            g = g.set_index("feature").loc[feats]
            ax.scatter(np.exp(g.coef), np.arange(len(feats)) + 0.2 * (i - 1), label=scen.replace("_", " "))
        ax.axvline(1, c="grey", ls=":")
        ax.set_yticks(range(len(feats)), feats)
        ax.set(xlabel="odds ratio for death within 12 months (age per 1 SD)", xscale="log")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(R / "fig_logreg_odds_ratios.png", dpi=150)

    print((R / "tables.md").read_text())
    print(f"Figures and tables in {R}")


if __name__ == "__main__":
    main()
