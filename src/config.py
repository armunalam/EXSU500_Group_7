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

SEED = 42
HORIZON_DAYS = 365  # binary endpoint: death within 12 months
AGE_RANGE = (18, 100)  # plausible adult range for range checks

# A column with more missing values than this in the cohort it comes from is
# flagged as "high missingness" in the column report (not dropped automatically).
HIGH_MISSING = 0.50
# A categorical column whose most common value covers more than this share is
# flagged as near-constant.
NEAR_CONSTANT = 0.95
