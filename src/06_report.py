"""Step 6: turn results/modelling/*.csv into the comparison tables and figures for the manuscript.

Tables (CSV, plus everything in tables.md), in results/modelling/:
    table_main_<scenario>.csv    AUROC, time-dependent AUROC, Uno's C, scaled Brier, O/E, calibration slope
    table_auroc_by_scenario.csv  AUROC [95% CI], models x scenarios
    table_uno_c_by_scenario.csv  Uno's C [95% CI], models x scenarios
    table_supplement.csv         AUPRC, sensitivity, specificity at the Youden threshold, scenario A
    table_risk_groups.csv        observed (Kaplan-Meier) vs predicted 12-month risk per risk tertile
    table_model_b_minus_a.csv    paired differences, only when Model B was run
Figures: fig_calibration.png, fig_decision_curves.png, fig_risk_groups_<scenario>.png,
         fig_auroc_forest.png, fig_logreg_odds_ratios.png

Usage:
    python src/06_report.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import HORIZON_DAYS, RESULTS_MODELLING as R
from metrics import kaplan_meier, km_risk
from models import MODELS

SCENARIOS = [  # (scenario, test_subset, column title)
    ("A_upenn_to_ucsf", "all", "A: UPenn → UCSF"),
    ("B_ucsf_to_upenn", "all", "B: UCSF → UPenn"),
    ("C_merged", "all", "C: merged split"),
    ("C_merged", "upenn part only", "C, UPenn patients"),
    ("C_merged", "ucsf part only", "C, UCSF patients"),
]
MAIN_METRICS = {"auroc": "AUROC", "td_auc": "Time-dep. AUROC (12 mo)", "uno_c": "Uno's C",
                "scaled_brier": "Scaled Brier", "oe_ratio": "O/E", "cal_slope": "Calibration slope"}
SUPP_METRICS = {"auprc": "AUPRC", "sensitivity": "Sensitivity", "specificity": "Specificity"}
PAIRED_METRICS = {"auroc": "AUROC", "td_auc": "Time-dep. AUROC", "uno_c": "Uno's C", "scaled_brier": "Scaled Brier"}
COLORS = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#17becf", "#ff7f0e", "#8c564b", "#e377c2"]


def fmt(est, lo, hi):
    if pd.isna(est):
        return "–"
    return f"{est:.2f}" if pd.isna(lo) else f"{est:.2f} ({lo:.2f}–{hi:.2f})"


def label(k):
    return MODELS[k].label if k in MODELS else k


def to_markdown(df, title, note=""):
    cols = [df.index.name or ""] + list(df.columns)
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([str(idx)] + [str(v) for v in r]) + " |" for idx, r in df.iterrows()]
    return "\n".join(lines) + (f"\n\n{note}" if note else "") + "\n"


def main():
    for stale in list(R.glob("table_*.csv")) + list(R.glob("fig_*.png")):  # outputs of earlier metric sets
        stale.unlink()
    m = pd.read_csv(R / "metrics_long.csv")
    preds = pd.read_csv(R / "test_predictions.csv")
    dca = pd.read_csv(R / "decision_curves.csv")
    order = [k for k in MODELS if k in set(m.model)]
    present = [(s, sub, t) for s, sub, t in SCENARIOS if ((m.scenario == s) & (m.test_subset == sub)).any()]
    md = []

    def cell(s, sub, k, metric):
        r = m[(m.scenario == s) & (m.test_subset == sub) & (m.model == k) & (m.metric == metric)]
        return fmt(*r.iloc[0][["estimate", "ci_low", "ci_high"]]) if len(r) else "–"

    # Main table per scenario
    for s, sub, title in present:
        t = pd.DataFrame({name: [cell(s, sub, k, met) for k in order] for met, name in MAIN_METRICS.items()},
                         index=pd.Index([label(k) for k in order], name="Model"))
        t.to_csv(R / f"table_main_{s}{'' if sub == 'all' else '_' + sub.split()[0]}.csv")
        info = m[(m.scenario == s) & (m.test_subset == sub)].iloc[0]
        md.append(to_markdown(t, f"{title}: risk of death within 12 months",
                              f"n = {int(info.n)} ({int(info.n_known_12m)} with a known 12-month outcome); "
                              f"observed (Kaplan–Meier) 12-month risk {info.observed_risk_12m:.2f}. "
                              "95% bootstrap CIs (1,000 resamples). O/E = observed / mean predicted risk."))

    # AUROC and Uno's C across scenarios
    for metric, name in [("auroc", "AUROC"), ("uno_c", "Uno's C")]:
        t = pd.DataFrame({title: [cell(s, sub, k, metric) for k in order] for s, sub, title in present},
                         index=pd.Index([label(k) for k in order], name="Model"))
        t.to_csv(R / f"table_{metric}_by_scenario.csv")
        md.append(to_markdown(t, f"{name} by scenario"))

    # Supplement: threshold metrics for the headline scenario
    t = pd.DataFrame({name: [cell("A_upenn_to_ucsf", "all", k, met) for k in order] for met, name in SUPP_METRICS.items()},
                     index=pd.Index([label(k) for k in order], name="Model"))
    t.to_csv(R / "table_supplement.csv")
    md.append(to_markdown(t, "Supplement: scenario A at the Youden threshold",
                          "Threshold chosen on out-of-fold training predictions; sensitivity and specificity use "
                          "patients with a known 12-month outcome only."))

    # Model B minus Model A
    paired_path = R / "paired_differences.csv"
    if paired_path.exists():
        p = pd.read_csv(paired_path)
        rows = {}
        for (s, sub, b), g in p.groupby(["scenario", "test_subset", "model_b"], sort=False):
            g = g.set_index("metric")
            rows[f"{s} ({sub}): {label(b)}"] = [fmt(*g.loc[met, ["difference", "ci_low", "ci_high"]]) for met in PAIRED_METRICS]
        t = pd.DataFrame.from_dict(rows, orient="index", columns=list(PAIRED_METRICS.values()))
        t.index.name = "Model B vs its Model A"
        t.to_csv(R / "table_model_b_minus_a.csv")
        md.append(to_markdown(t, "Does MRI add? Model B minus Model A (paired bootstrap)",
                              "A CI that excludes 0 means the MRI volumes changed performance."))
    else:
        md.append("### Model B minus Model A\n\nNot run: no MRI volumes file (see README).\n")

    # Risk groups (risk plot): observed vs predicted risk per tertile
    rg = []
    for (s, k), g in preds.groupby(["scenario", "model"], sort=False):
        for grp, gg in g.groupby("risk_group"):
            rg.append({"scenario": s, "model": label(k), "risk_group": int(grp), "n": len(gg), "deaths": int(gg.event.sum()),
                       "mean_predicted_12m": round(gg.risk_12m.mean(), 3),
                       "observed_km_12m": round(km_risk(gg.time_days, gg.event, HORIZON_DAYS), 3)})
    rg = pd.DataFrame(rg)
    rg.to_csv(R / "table_risk_groups.csv", index=False)
    md.append(to_markdown(rg[rg.scenario == "A_upenn_to_ucsf"].drop(columns="scenario").set_index("model"),
                          "Risk groups, scenario A (tertile cut points fixed on UPenn training data)"))
    (R / "tables.md").write_text("\n".join(md))

    scen3 = [s for s in ["A_upenn_to_ucsf", "B_ucsf_to_upenn", "C_merged"] if s in set(preds.scenario)]
    col = {k: COLORS[i % len(COLORS)] for i, k in enumerate(order)}

    # Calibration: mean predicted vs Kaplan-Meier observed risk, quintiles of predicted risk
    fig, axes = plt.subplots(1, len(scen3), figsize=(4.4 * len(scen3), 4.2), squeeze=False)
    for ax, s in zip(axes[0], scen3):
        for k in order:
            g = preds[(preds.scenario == s) & (preds.model == k)]
            bins = pd.qcut(g.risk_12m.rank(method="first"), 5, labels=False)
            pts = [(gg.risk_12m.mean(), km_risk(gg.time_days, gg.event, HORIZON_DAYS)) for _, gg in g.groupby(bins)]
            ax.plot(*zip(*pts), "o-", color=col[k], label=label(k), ms=4)
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set(title=s.replace("_", " "), xlabel="mean predicted 12-month risk", ylabel="observed (Kaplan–Meier)",
               xlim=(0, 1), ylim=(0, 1))
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(R / "fig_calibration.png", dpi=150)

    # Decision curves
    fig, axes = plt.subplots(1, len(scen3), figsize=(4.4 * len(scen3), 4.2), squeeze=False)
    for ax, s in zip(axes[0], scen3):
        d = dca[dca.scenario == s]
        for k in order:
            dk = d[d.model == k]
            ax.plot(dk.threshold, dk.net_benefit, color=col[k], label=label(k))
        first = d[d.model == order[0]]
        ax.plot(first.threshold, first.treat_all, "k--", lw=1, label="Treat all")
        ax.axhline(0, color="k", lw=1, label="Treat none")
        top = d.net_benefit.max()
        ax.set(title=s.replace("_", " "), xlabel="risk threshold", ylabel="net benefit", xlim=(0.05, 0.8),
               ylim=(-0.05, max(top, 0.05) * 1.15))
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(R / "fig_decision_curves.png", dpi=150)

    # Risk plot: Kaplan-Meier survival by predicted-risk tertile, one panel per model
    for s in scen3:
        fig, axes = plt.subplots(1, len(order), figsize=(3.3 * len(order), 3.4), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], order):
            g = preds[(preds.scenario == s) & (preds.model == k)]
            for grp, gg in g.groupby("risk_group"):
                t, sv = kaplan_meier(gg.time_days / 30.44, gg.event)
                ax.step(np.r_[0, t], np.r_[1, sv], where="post",
                        label=["low", "middle", "high"][int(grp) - 1] + f" (n={len(gg)})")
            ax.axvline(12, ls=":", c="grey")
            ax.set(title=label(k), xlabel="months", xlim=(0, 48))
            ax.legend(frameon=False, fontsize=7)
        axes[0][0].set_ylabel("survival")
        fig.suptitle(f"{s.replace('_', ' ')}: survival by predicted-risk group", fontsize=10)
        fig.tight_layout()
        fig.savefig(R / f"fig_risk_groups_{s}.png", dpi=150)

    # AUROC forest
    auc = m[m.metric == "auroc"]
    fig, axes = plt.subplots(1, len(present), figsize=(3.2 * len(present), 3.2), sharey=True, squeeze=False)
    for ax, (s, sub, title) in zip(axes[0], present):
        e = auc[(auc.scenario == s) & (auc.test_subset == sub)].set_index("model").loc[order[::-1]]
        ax.errorbar(e.estimate, range(len(e)), xerr=[e.estimate - e.ci_low, e.ci_high - e.estimate],
                    fmt="o", color="#1b5e6b", ecolor="#8fb3ba", capsize=2)
        ax.axvline(0.5, ls=":", c="grey")
        ax.set_yticks(range(len(e)), [label(k) for k in e.index])
        ax.set(title=title, xlabel="AUROC (95% CI)", xlim=(0.35, 0.95))
    fig.tight_layout()
    fig.savefig(R / "fig_auroc_forest.png", dpi=150)

    # Logistic-regression odds ratios per scenario (interpretability)
    coefs = pd.read_csv(R / "coefficients.csv")
    lr = coefs[coefs.model == "logreg"]
    if len(lr):
        feats = list(lr.feature.unique())
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        for i, (s, g) in enumerate(lr.groupby("scenario")):
            g = g.set_index("feature").loc[feats]
            ax.scatter(np.exp(g.coef), np.arange(len(feats)) + 0.2 * (i - 1), label=s.replace("_", " "))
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
