"""Konfigurasi path project, subset dataset, dan pemetaan kelas kekeruhan air."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATASET_DIR = DATA_DIR / "raw" / "WaTur-Water-Turbidity-Dataset-main"
PROCESSED_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"

SUBSETS = ["Clear Plastic", "Text", "Kaolin", "Formazine"]

CLASS_NAMES = {
    0: "Jernih (0-1 NTU)",
    1: "Agak Keruh (2.5-10 NTU)",
    2: "Keruh (40 NTU)",
}

CLASS_SHORT_NAMES = {
    0: "Jernih",
    1: "Agak Keruh",
    2: "Keruh",
}

TARGET_SIZE = (244, 244)
ROI_MARGIN_RATIO = 0.08


def map_ntu_to_3class(ntu_value: float) -> int:
    """Memetakan nilai NTU numerik menjadi 3 tingkat kekeruhan."""
    if ntu_value <= 1.0:
        return 0
    if ntu_value <= 10.0:
        return 1
    return 2

