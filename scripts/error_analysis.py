import sys
import shutil
from pathlib import Path

import pandas as pd
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.evaluation.error_analysis import ErrorAnalyzer
from src.data.ucmerced_dataset import UCMercedDataset


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

mapping = {
    "agricultural":0,
    "forest":1,
    "freeway":2,
    "denseresidential":3,
    "mediumresidential":3,
    "sparseresidential":3,
    "river":4
}

prediction_mapping = {
    0:0,
    1:1,
    3:2,
    7:3,
    8:4
}

class_names = [
    "AnnualCrop",
    "Forest",
    "Highway",
    "Residential",
    "River"
]

dataset = UCMercedDataset(
    "dataset/UCMerced/Images"
)

model = ResNet18Classifier()

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

model.eval()

analyzer = ErrorAnalyzer(
    model,
    device
)

errors = []

for image_path, label in dataset.images:

    cls = dataset.classes[label]

    if cls not in mapping:
        continue

    gt = mapping[cls]

    pred, confidence = analyzer.predict(image_path)

    if pred not in prediction_mapping:
        continue

    pred = prediction_mapping[pred]

    if pred != gt:

        errors.append({

            "image":str(image_path),

            "true":class_names[gt],

            "predicted":class_names[pred],

            "confidence":confidence

        })

errors = sorted(
    errors,
    key=lambda x:x["confidence"],
    reverse=True
)

errors = errors[:5]

Path("outputs/error_analysis").mkdir(
    parents=True,
    exist_ok=True
)

for i,error in enumerate(errors):

    shutil.copy(
        error["image"],
        f"outputs/error_analysis/error_{i+1}.tif"
    )

pd.DataFrame(errors).to_csv(
    "outputs/reports/error_analysis.csv",
    index=False
)

print(pd.DataFrame(errors))

print()

print("Saved Top-5 Misclassified Images")