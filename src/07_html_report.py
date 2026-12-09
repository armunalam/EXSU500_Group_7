"""Step 7: collect every table and figure into one self-contained HTML report.

Reads the outputs of steps 02-06 (results/preprocessing/ and results/modelling/) and writes
results/report.html. Figures are embedded as base64 images, so the file can be opened or shared
on its own. Run it after 06_report.py (run_all.py does this for you).

Usage:
    python src/07_html_report.py
"""
import base64
import html
import subprocess
from datetime import datetime

import pandas as pd

from config import HORIZON_DAYS, REPORTS, RESULTS_MODELLING, ROOT, TAU_DAYS

OUT = ROOT / "results" / "report.html"
SCENARIO_TITLES = {
    "A_upenn_to_ucsf": "Scenario A: train UPenn, test UCSF (primary)",
    "B_ucsf_to_upenn": "Scenario B: train UCSF, test UPenn",
    "C_merged": "Scenario C: merged random split",
    "C_merged_upenn": "Scenario C, UPenn patients in the merged test set",
    "C_merged_ucsf": "Scenario C, UCSF patients in the merged test set",
}
METRIC_NOTES = [
    ("Risk", f"each model's predicted probability of death within {HORIZON_DAYS} days of surgery."),
    ("AUROC", "how well the risk ranks patients who died within 12 months above those who did not "
              "(patients with a known 12-month outcome only)."),
    ("Time-dep. AUROC", "the same at 12 months, with patients censored earlier kept through censoring weights."),
    ("Uno's C", f"concordance of the risk with survival time, censoring-weighted, truncated at {TAU_DAYS // 365} years."),
    ("Scaled Brier", "1 − Brier(model) / Brier(giving everyone the training cohort's average risk). "
                     "0 = no better than knowing nothing, higher is better."),
    ("O/E", "observed (Kaplan–Meier) 12-month risk divided by the mean predicted risk. 1 = right on average."),
    ("Calibration slope", "1 = predicted risks spread exactly as much as observed; below 1 = too extreme, "
                          "above 1 = too compressed."),
    ("Decision curve", "net benefit of acting on patients whose risk is above a threshold, compared with "
                       "acting on everyone or no one."),
    ("Risk groups", "tertiles of predicted risk, with cut points fixed on the training data."),
]

CSS = """
/* Always white background with black text, whatever the viewer's light/dark setting. */
:root { color-scheme: light; --bg:#ffffff; --fg:#000000; --muted:#000000; --line:#c8c8c8; --head:#f0f0f0; --accent:#1b5e6b; --note:#f7f7f7; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1120px; margin:0 auto; padding:32px 16px 64px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:21px; margin:44px 0 10px; padding-top:8px; border-top:1px solid var(--line); }
h3 { font-size:16px; margin:26px 0 8px; } .meta, .caption { color:var(--muted); font-size:13px; }
.banner { background:var(--note); border-left:4px solid var(--accent); padding:10px 14px; margin:18px 0; font-size:14px; }
nav ol { columns:2; font-size:14px; padding-left:18px; } a { color:var(--accent); }
.tablewrap { overflow-x:auto; margin:6px 0 4px; }
table { border-collapse:collapse; font-size:13px; min-width:60%; }
th, td { border:1px solid var(--line); padding:5px 8px; text-align:left; vertical-align:top; }
th { background:var(--head); font-weight:600; } tbody tr:nth-child(even) td { background:var(--note); }
img.fig { max-width:100%; height:auto; border:1px solid var(--line); border-radius:4px; margin:6px 0; }
dl { display:grid; grid-template-columns:max-content 1fr; gap:4px 14px; font-size:14px; } dt { font-weight:600; }
"""


def esc(x):
    return html.escape(str(x))


def table_html(df, index=True):
    return f'<div class="tablewrap">{df.to_html(index=index, escape=True, border=0, na_rep="–")}</div>'


def read_csv(path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


def figure(path, caption=""):
    if not path.exists():
        return f'<p class="caption">Figure not found: {esc(path.name)}</p>'
    data = base64.b64encode(path.read_bytes()).decode()
    cap = f'<p class="caption">{esc(caption)}</p>' if caption else ""
    return f'<img class="fig" alt="{esc(caption or path.stem)}" src="data:image/png;base64,{data}">{cap}'


def git_version():
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "run_all.py"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return f"{rev}{' + uncommitted code changes' if dirty else ''}" if rev else "unknown"
    except OSError:
        return "unknown"


def main():
    M = RESULTS_MODELLING
    sections = []  # (anchor, title, html)

    # ---- Data
    parts = []
    flow = read_csv(REPORTS / "cohort_flow.csv")
    if flow is not None:
        parts.append("<h3>Cohort flow</h3>" + table_html(flow, index=False))
    t1 = read_csv(REPORTS / "table1.csv")
    if t1 is not None:
        parts.append("<h3>Baseline characteristics (analysed cohorts)</h3>" + table_html(t1, index=False))
    vd = read_csv(REPORTS / "variable_decisions.csv")
    if vd is not None:
        parts.append("<h3>Which variables became predictors, and why</h3>"
                     + table_html(vd[["variable", "upenn_pct_missing", "ucsf_pct_missing", "decision", "reason"]], index=False))
    parts.append(figure(REPORTS / "km_and_age.png", "Kaplan–Meier survival by cohort and by MGMT status (UPenn), and age distributions."))
    parts.append(figure(REPORTS / "predictor_missingness.png", "Missing values in the predictors."))
    sections.append(("data", "Data", "\n".join(parts)))

    # ---- Evaluation design
    split = read_csv(M / "split_summary.csv")
    if split is not None:
        sections.append(("design", "Evaluation design",
                         "<p>Splits are declared before modelling. Hyperparameters are tuned by 5-fold cross-validation on "
                         "the training rows only; each test set is used once.</p>" + table_html(split, index=False)))

    # ---- Results per scenario
    metrics = read_csv(M / "metrics_long.csv")
    parts = []
    for key, title in SCENARIO_TITLES.items():
        t = read_csv(M / f"table_main_{key}.csv", index_col=0)
        if t is None:
            continue
        scenario = "C_merged" if key.startswith("C_merged") else key
        subset = {"C_merged_upenn": "upenn part only", "C_merged_ucsf": "ucsf part only"}.get(key, "all")
        cap = ""
        if metrics is not None:
            info = metrics[(metrics.scenario == scenario) & (metrics.test_subset == subset)]
            if len(info):
                i = info.iloc[0]
                cap = (f"Test set n = {int(i.n)} ({int(i.n_known_12m)} with a known 12-month outcome); observed "
                       f"(Kaplan–Meier) 12-month risk {i.observed_risk_12m:.2f}. 95% bootstrap CIs in brackets.")
        parts.append(f"<h3>{esc(title)}</h3>" + table_html(t) + f'<p class="caption">{esc(cap)}</p>')
    sections.append(("results", "Results by scenario", "\n".join(parts)))

    # ---- Comparisons across scenarios
    parts = []
    for name, title in [("table_auroc_by_scenario.csv", "AUROC by scenario"), ("table_uno_c_by_scenario.csv", "Uno's C by scenario")]:
        t = read_csv(M / name, index_col=0)
        if t is not None:
            parts.append(f"<h3>{title}</h3>" + table_html(t))
    parts.append(figure(M / "fig_auroc_forest.png", "AUROC with 95% CIs, by scenario."))
    sections.append(("compare", "Comparison across scenarios", "\n".join(parts)))

    # ---- Calibration, decision curves, risk groups
    parts = [figure(M / "fig_calibration.png", "Calibration: mean predicted vs Kaplan–Meier observed 12-month risk, "
                                               "by quintile of predicted risk. The dotted line is perfect calibration."),
             "<h3>Decision curves</h3>",
             figure(M / "fig_decision_curves.png", "Net benefit by risk threshold. A model is useful where its curve is "
                                                   "above both 'treat all' (dashed) and 'treat none' (zero).")]
    sections.append(("calibration", "Calibration and clinical usefulness", "\n".join(parts)))

    parts = []
    for key in ["A_upenn_to_ucsf", "B_ucsf_to_upenn", "C_merged"]:
        parts.append(f"<h3>{esc(SCENARIO_TITLES[key])}</h3>" + figure(M / f"fig_risk_groups_{key}.png",
                     "Kaplan–Meier survival by predicted-risk tertile; dotted line at 12 months."))
    rg = read_csv(M / "table_risk_groups.csv")
    if rg is not None:
        parts.append("<h3>Observed vs predicted risk per group</h3>" + table_html(rg, index=False))
    sections.append(("riskgroups", "Risk groups", "\n".join(parts)))

    # ---- Model B
    b = read_csv(M / "table_model_b_minus_a.csv", index_col=0)
    sections.append(("modelb", "Does MRI add? (Model B minus Model A)",
                     table_html(b) + '<p class="caption">Paired bootstrap differences; a CI that excludes 0 means '
                                     'the MRI volumes changed performance.</p>' if b is not None else
                     "<p>Model B has not been run: no MRI volumes file (<code>data/external/mri_volumes.csv</code>).</p>"))

    # ---- Supplement and interpretability
    parts = []
    s = read_csv(M / "table_supplement.csv", index_col=0)
    if s is not None:
        parts.append("<h3>Scenario A at the Youden threshold</h3>" + table_html(s)
                     + '<p class="caption">Threshold chosen on out-of-fold training predictions.</p>')
    parts.append("<h3>Logistic-regression odds ratios</h3>"
                 + figure(M / "fig_logreg_odds_ratios.png", "Odds ratio per predictor for each training scenario (age per 1 SD)."))
    cv = read_csv(M / "cv_summary.csv")
    if cv is not None:
        parts.append("<h3>Chosen hyperparameters</h3>" + table_html(cv, index=False))
    sections.append(("supplement", "Supplement", "\n".join(parts)))

    sections.append(("glossary", "How to read the metrics",
                     "<dl>" + "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in METRIC_NOTES) + "</dl>"))

    toc = "".join(f'<li><a href="#{a}">{esc(t)}</a></li>' for a, t, _ in sections)
    body = "".join(f'<section id="{a}"><h2>{esc(t)}</h2>{h}</section>' for a, t, h in sections)
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Glioblastoma Survival Results</title><style>{CSS}</style></head>
<body><main>
<h1>Predicting 12-month survival in IDH-wildtype glioblastoma</h1>
<p class="meta">EXSU 500 Group 7 · generated {datetime.now():%Y-%m-%d %H:%M} · code version {esc(git_version())}</p>
<div class="banner">Course prototype for research and education only. Not a medical device and not for clinical use.</div>
<nav><ol>{toc}</ol></nav>
{body}
</main></body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
