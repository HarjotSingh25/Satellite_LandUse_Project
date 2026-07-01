from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "outputs/models/resnet18_best.pt"

BASELINE_MODEL_PATH = PROJECT_ROOT / "outputs/models/baseline_best.pt"

EUROSAT_DATASET = PROJECT_ROOT / "dataset/eurosat/2750"

UCMERCED_DATASET = PROJECT_ROOT / "dataset/UCMerced/Images"

OUTPUTS = PROJECT_ROOT / "outputs"

FIGURES = OUTPUTS / "figures"

REPORTS = OUTPUTS / "reports"

ERROR_ANALYSIS = OUTPUTS / "error_analysis"

TEMP = PROJECT_ROOT / "dashboard/temp"

CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]