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
python run_all.py                 # runs every step below, then writes results/report.html

# or step by step:
python src/01_download_data.py   # download clinical CSVs from TCIA
python src/02_clean.py           # per-cohort cleaning, cohort flow, quality checks
python src/03_harmonise.py       # shared schema, predictor selection, Table 1, KM curves
python src/04_make_splits.py     # declare the three evaluation scenarios (A, B, C) before modelling
python src/05_train_evaluate.py  # tune on training data only, evaluate once on test data (under a minute)
python src/06_report.py          # comparison tables and figures
python src/07_html_report.py     # one self-contained HTML report with every table and figure
```
Outputs: `data/interim/` (cleaned, all columns kept), `data/processed/` (harmonised cohorts), `data/splits/` (declared splits), `results/preprocessing/` (data reports and figures), `results/modelling/` (metrics, tables, figures), `results/report.html` (everything in one page; open it in a browser).

## Modelling and evaluation
**Task.** Each model outputs a **risk**: the predicted probability of death within 12 months of surgery, from age, sex, extent of resection (GTR vs not) and MGMT status (methylated / unmethylated / unknown). For logistic regression, random forest and the MLP this is the predicted probability of the "died within 12 months" class, trained on patients with a known 12-month outcome. For the Cox model it is 1 − S(12 months) from its survival curve, trained on every patient including those censored early.

**Three scenarios (declared in `src/04_make_splits.py`):**
| Scenario | Train (tuned by 5-fold CV) | Test (touched once) |
|---|---|---|
| A. UPenn → UCSF (headline) | all UPenn (499) | resected UCSF (326) |
| B. UCSF → UPenn (robustness) | resected UCSF (326) | all UPenn (499) |
| C. Merged (825) | 70% train + 15% validation, pooled for CV | random 15%, stratified on cohort × 12-month outcome |

**Models (`src/models.py`).** Baseline: logistic regression on age only. Contenders (age, sex, EOR, MGMT): L2 logistic regression, ridge Cox, random forest, small MLP. **Model B** is each contender plus MRI tumour volumes; it runs only when `data/external/mri_volumes.csv` exists, with columns `patient_id, vol_enhancing, vol_necrotic, vol_edema` (cm³). The clinical tables do not contain these volumes. Preprocessing (imputation, scaling, one-hot, log of volumes) is fitted inside every training fold.

**Metrics (`src/metrics.py`).** Patients censored before 12 months are kept through inverse-probability-of-censoring weights.
- AUROC for death within 12 months (patients with a known 12-month outcome).
- Time-dependent AUROC at 12 months and Uno's C (truncated at 3 years), both censoring-weighted.
- Scaled Brier score: 1 − Brier(model) / Brier(predicting the training cohort's average risk for everyone).
- Calibration: O/E ratio (Kaplan–Meier observed / mean predicted risk), calibration slope, and a calibration plot by risk quintile.
- Decision curve (net benefit) and a risk plot (Kaplan–Meier survival by predicted-risk tertile, cut points fixed on training data).
- Model B minus Model A: paired bootstrap differences in AUROC, time-dependent AUROC, Uno's C and scaled Brier.
- Supplement: AUPRC, sensitivity and specificity at the Youden threshold chosen on training data.

95% CIs come from 1,000 bootstrap resamples of the test set, shared by all models.

## Using the trained models (web app)
`python src/05_train_evaluate.py` (or `run_all.py`) saves the validated models: the scenario-A fits, trained on UPenn and tested once on UCSF.

| File in `models/` | Model |
|---|---|
| `age_only_logreg_upenn_trained.joblib` | Logistic regression, age only (baseline) |
| `logreg_upenn_trained.joblib` | L2 logistic regression |
| `cox_ph_upenn_trained.joblib` | Ridge Cox |
| `random_forest_upenn_trained.joblib` | Random forest |
| `mlp_upenn_trained.joblib` | MLP (small neural network) |
| `manifest.json` | Model keys and labels (for the dropdown), allowed inputs, package versions, UCSF test results |

Each file is a full scikit-learn pipeline (preprocessing + model). It takes the raw inputs and returns the predicted probability of death within 12 months. `src/predict.py` loads them and checks the inputs:

```python
import sys; sys.path.insert(0, "src")
from predict import list_models, predict_risk
list_models()   # [(key, label), ...] for the dropdown
predict_risk("cox_ph", {"age": 65, "sex": "M", "eor": "GTR", "mgmt": "methylated"})   # -> 0.325
```

- **Inputs:** `age` (18–100), `sex` (F/M), `eor` (GTR/non-GTR), `mgmt` (methylated/unmethylated). EOR and MGMT may be left empty when unknown. Invalid input raises a `ValueError` with a readable message.
- **Requirements:** use the package versions in `requirements.txt`, and keep `src/` importable, because the Cox model is defined in `src/models.py`. Only load joblib files produced by this pipeline: loading one runs code.
- **Display:** any interface must show that it is a course prototype, not a medical device and not for clinical use.

## Preprocessing summary
| Step | What we do | Evidence file |
|---|---|---|
| Missing tokens | "Not Available", "NA", "unknown", blanks → missing. MGMT "Indeterminate" is kept until harmonisation | `column_profile_clean.csv` |
| Duplicates / units of analysis | One row per patient. UPenn `_21` rows are re-operations at recurrence (the survival clock restarts in 100% of paired patients), so only baseline `_11` rows are kept | `upenn_timepoint_analysis.csv`, `duplicate_checks.csv` |
| Outcome | UPenn: deceased → death days; alive / lost to follow-up / uncertain date of death → censored at last contact. UCSF: OS + status | `upenn_survival_status_vs_time_columns.csv` |
| Eligibility | IDH-wildtype glioblastoma with survival recorded; UCSF biopsy-only patients (no resection, n = 41) excluded | `cohort_flow.csv` |
| Range / outlier checks | Age 18–100 and positive survival time (0 failures). IQR outliers are flagged, not removed | `range_checks.csv` |
| Harmonisation | EOR → GTR vs non-GTR. MGMT → methylated / unmethylated / missing (indeterminate → missing) | `recoding_audit.csv` |
| Predictor selection | Pre-stated rule: recorded in both cohorts and ≤50% missing in UPenn (MGMT exempt: "not tested" is a category). Result: age, sex, EOR, MGMT | `variable_decisions.csv`, `missingness_vs_outcome.csv` |
| 12-month outcome | `death_12m` = died ≤365 days. Left empty if censored before 365 days (used for training the classifiers and for AUROC) | `table1.csv` |
| Learned steps (imputation, scaling, one-hot) | Defined in `src/preprocessing.py` and **fitted inside training folds only** | — |

### Results so far (scenario A, UPenn → UCSF; full tables in `results/modelling/tables.md`)
- Discrimination is modest and similar across models: AUROC 0.67–0.71 and Uno's C 0.62–0.64 for the contenders, against 0.69 and 0.60 for the age-only baseline. The 95% CIs overlap, so no model is clearly better, and age carries most of the signal.
- Scaled Brier scores are 0.11–0.15 (baseline 0.10): the risks are better than predicting the average for everyone, but not by much.
- Calibration-in-the-large varies by model: O/E 0.85 for Cox, 0.90 random forest, 1.05 logistic regression, 1.08 MLP.
- Risk tertiles separate clearly on UCSF (Kaplan–Meier plots), and the decision curves show net benefit over "treat all" from about 25–30% risk.
- Model B has not been run (no MRI volumes file yet).

## Interface URL
https://gbm-survival-exsu500.streamlit.app/

## Generative AI Statement
Parts of the repository have been written, refined, or reviewed by Claude Sonnet 5.5. It was also used to help draft the study-design diagram and a prototype calculator layout. We also used it to write and debug the code for the web interface. The authors reviewed, tested and deployed all codes. The authors cross-checked reported cohort numbers against the source data files. We take full responsibility for the content.
Additionally, the powerpoint presentation used in the video presentation for the EXSU 500 course was generated with Claude Sonnet 5.5, using the manuscript as a reference. Claude Sonnet 5.5 was also used to help with script language editing for the presentation.
