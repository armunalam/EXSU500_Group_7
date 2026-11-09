# EXSU500 Group 7 Project
## Problem
Patients with glioblastoma need counselling about survival post resection. We want to create a mortality risk score with the clinical and surgical resection factors including age, sex, extent of resection, MGMT status, KPS score.

## Proposed datasets: 

_We would like to use two datasets to answer this question. These contain both imaging and clinical data, but we will only use the clinical data dataset._

1. UCSF-PDGM | The University of California San Francisco Preoperative Diffuse Glioma MRI (Clinical Data only: https://www.cancerimagingarchive.net/collection/ucsf-pdgm/)

2. UPENN-GBM | Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (Clinical Data only : https://www.cancerimagingarchive.net/collection/upenn-gbm/)

## Data access and licence
Both datasets are public on The Cancer Imaging Archive (TCIA) under **CC BY 4.0**. We use only:
- `UPENN-GBM_clinical_info_v2.1.csv`
- `UCSF-PDGM-metadata_v5.csv` (plus its glossary)

`src/01_download_data.py` fetches them into `data/raw/` and records SHA-256 hashes in `data/raw/manifest.json`.

## How to run (so far)
```bash
pip install -r requirements.txt
python src/01_download_data.py   # download clinical CSVs from TCIA
python src/02_clean.py           # per-cohort cleaning, cohort flow, quality checks
python src/03_harmonise.py       # shared schema, predictor selection, Table 1, KM curves
python src/04_make_splits.py     # declare the three evaluation scenarios (A, B, C) before modelling
python src/05_train_evaluate.py  # tune on training data only, evaluate once on test data (~10-20 min)
python src/06_report.py          # comparison tables and figures
```
Outputs: `data/interim/` (cleaned, all columns kept), `data/processed/` (harmonised cohorts), `data/splits/` (declared splits), `results/preprocessing/` (data reports and figures), `results/modelling/` (metrics, tables, figures).

## Modelling and evaluation
**Task.** Predict death within 12 months of surgery from age, sex, extent of resection (GTR vs not) and MGMT status (methylated / unmethylated / unknown). Patients censored before 12 months have no label and are excluded from the classification metrics. The Cox model and the C-index use every patient.

**Three scenarios (declared in `src/04_make_splits.py`):**
| Scenario | Train (tuned by 5-fold CV) | Test (touched once) |
|---|---|---|
| A. UPenn → UCSF (headline) | all UPenn | all UCSF |
| B. UCSF → UPenn (robustness) | all UCSF | all UPenn |
| C. Merged | 70% of pooled data, plus 15% validation pooled into the CV | random 15%, stratified on cohort × 12-month outcome |

**Models.** Majority class, age-only logistic regression, logistic regression, Cox proportional hazards, decision tree, random forest, gradient boosting, SVM (RBF), small neural network (MLP), small transformer. Hyperparameter grids are in `src/models.py`. Preprocessing (imputation, scaling, one-hot) is fitted inside every training fold.

**Metrics.** ROC-AUC (primary), AUPRC, accuracy, F1, sensitivity and specificity at a threshold chosen on training data (Youden's J), Brier score, calibration slope/intercept, and the C-index. 95% CIs come from 1,000 bootstrap resamples of the test set.

## Preprocessing summary
| Step | What we do | Evidence file |
|---|---|---|
| Missing tokens | "Not Available", "NA", "unknown", blanks → missing. MGMT "Indeterminate" is kept until harmonisation | `column_profile_clean.csv` |
| Duplicates / units of analysis | One row per patient. UPenn `_21` rows are re-operations at recurrence (the survival clock restarts in 100% of paired patients), so only baseline `_11` rows are kept | `upenn_timepoint_analysis.csv`, `duplicate_checks.csv` |
| Outcome | UPenn: deceased → death days; alive / lost to follow-up / uncertain date of death → censored at last contact. UCSF: OS + status | `upenn_survival_status_vs_time_columns.csv` |
| Eligibility | IDH-wildtype glioblastoma with survival recorded | `cohort_flow.csv` |
| Range / outlier checks | Age 18–100 and positive survival time (0 failures). IQR outliers are flagged, not removed | `range_checks.csv` |
| Harmonisation | EOR → GTR vs non-GTR. MGMT → methylated / unmethylated / missing (indeterminate → missing) | `recoding_audit.csv` |
| Predictor selection | Pre-stated rule: recorded in both cohorts and ≤50% missing in UPenn (MGMT exempt: "not tested" is a category). Result: age, sex, EOR, MGMT | `variable_decisions.csv`, `missingness_vs_outcome.csv` |
| Binary label | `death_12m` = died ≤365 days. Left empty if censored before 365 days | `table1.csv` |
| Learned steps (imputation, scaling, one-hot) | Defined in `src/preprocessing.py` and **fitted inside training folds only** | — |

### Results so far (ROC-AUC, 12-month death; full tables in `results/modelling/tables.md`)
- Cross-site discrimination is modest and similar across model families: about 0.70–0.75 for UPenn → UCSF and 0.66–0.72 for UCSF → UPenn. The 95% CIs of the models overlap, so no family is clearly better.
- Age alone (logistic regression) already reaches 0.70 / 0.66, so EOR, MGMT and sex add little.
- The single merged 15% test split (n = 130) gave lower AUCs (0.60–0.64, CI roughly 0.5–0.75) than the cross-validated AUC on its own training data (0.72–0.74). That test set is too small to be informative on its own; compare it with the CV column in the "Internal vs held-out" table rather than reading it as a site effect.
- The MGMT coefficient differs by training cohort (log-odds about −1.15 when trained on UPenn, −0.18 when trained on UCSF), consistent with the different MGMT assays.
- Thresholds chosen on one cohort do not transfer well (for example B: transformer sensitivity 0.94 but specificity about 0.2), so accuracy and F1 in the cross-site rows mostly reflect that calibration shift.

## Generative AI Statement

Parts of the repository have been written, refined, or reviewed by Claude Sonnet 5.5.