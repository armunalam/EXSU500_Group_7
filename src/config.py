"""Shared paths and constants for the Group 7 pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "results" / "preprocessing"

TCIA_BASE = "https://www.cancerimagingarchive.net/wp-content/uploads/"

# Clinical files only (no imaging). Versions pinned so results are reproducible.
DATASETS = {
    "upenn": {
        "file": "UPENN-GBM_clinical_info_v2.1.csv",
        "collection": "https://www.cancerimagingarchive.net/collection/upenn-gbm/",
        "licence": "CC BY 4.0",
    },
    "ucsf": {
        "file": "UCSF-PDGM-metadata_v5.csv",
        "collection": "https://www.cancerimagingarchive.net/collection/ucsf-pdgm/",
        "licence": "CC BY 4.0",
    },
    "ucsf_glossary": {
        "file": "UCSF-PDGM-metadata_glossary.csv",
        "collection": "https://www.cancerimagingarchive.net/collection/ucsf-pdgm/",
        "licence": "CC BY 4.0",
    },
}

DATA_SPLITS = ROOT / "data" / "splits"
RESULTS_MODELLING = ROOT / "results" / "modelling"
MODELS_DIR = ROOT / "models"

SEED = 42
N_FOLDS = 5  # stratified CV folds used for hyperparameter tuning
N_BOOT = 1000  # bootstrap resamples of the test set for 95% CIs
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / validation / test for the merged scenario
HORIZON_DAYS = 365  # risk horizon: probability of death within 12 months
TAU_DAYS = 3 * 365  # truncation time for Uno's C (follow-up beyond this is too sparse at UCSF)
DCA_THRESHOLDS = [round(x, 2) for x in [i / 100 for i in range(5, 81)]]  # decision-curve risk thresholds
N_RISK_GROUPS = 3  # risk plot: tertiles of predicted risk, cut points fixed on training data

# Model B: optional MRI tumour volumes (cm^3), one row per patient_id. Not part of the
# clinical tables; Model B is skipped until this file exists.
VOLUMES_FILE = ROOT / "data" / "external" / "mri_volumes.csv"

# Models saved for the web app: the validated scenario-A fits (trained on UPenn, tested on UCSF),
# one joblib file per model plus models/manifest.json describing inputs, files and test results.
DEPLOY_SCENARIO = "A_upenn_to_ucsf"
MANIFEST_FILE = MODELS_DIR / "manifest.json"
AGE_RANGE = (18, 100)  # plausible adult range for range checks

# A column with more missing values than this in the cohort it comes from is
# flagged as "high missingness" in the column report (not dropped automatically).
HIGH_MISSING = 0.50
# A categorical column whose most common value covers more than this share is
# flagged as near-constant.
NEAR_CONSTANT = 0.95
