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
```
Outputs: `data/interim/` (cleaned, all columns kept), `data/processed/` (`dev_upenn.csv` = development set, `external_ucsf.csv` = external test set), `results/preprocessing/` (reports and figures).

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
