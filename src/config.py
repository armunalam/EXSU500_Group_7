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
