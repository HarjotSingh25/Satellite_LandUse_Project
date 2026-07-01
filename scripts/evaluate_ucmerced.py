import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from torch.utils.data import DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.data.ucmerced_dataset import UCMercedDataset

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device :", device)

dataset = UCMercedDataset("dataset/UCMerced/Images")

print("Original Dataset Size :", len(dataset))

eurosat_mapping = {
    "agricultural": 0,
    "forest": 1,
    "freeway": 2,
    "denseresidential": 3,
    "mediumresidential": 3,
    "sparseresidential": 3,
    "river": 4,
}

prediction_mapping = {
    0: 0,
    1: 1,
    3: 2,
    7: 3,
    8: 4,
}

filtered = []

for image_path, label in dataset.images:

    cls = dataset.classes[label]

    if cls in eurosat_mapping:

        filtered.append(
            (
                image_path,
                eurosat_mapping[cls]
            )
        )

dataset.images = filtered

print("Filtered Dataset Size :", len(dataset))

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

model = ResNet18Classifier()

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

model.to(device)
model.eval()

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels, _ in loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1).cpu()

        for gt, pred in zip(labels.numpy(), predictions.numpy()):

            if pred in prediction_mapping:

                y_true.append(gt)
                y_pred.append(prediction_mapping[pred])

class_names = [
    "AnnualCrop",
    "Forest",
    "Highway",
    "Residential",
    "River"
]

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

print("\nUC Merced Holdout (5-Class)")
print("--------------------------------")
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

Path("outputs/reports").mkdir(
    parents=True,
    exist_ok=True
)

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    "outputs/reports/ucmerced_holdout_report.csv"
)

cm = confusion_matrix(
    y_true,
    y_pred
)

plt.figure(figsize=(7,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("UC Merced Holdout (5-Class)")

Path("outputs/figures").mkdir(
    parents=True,
    exist_ok=True
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/ucmerced_holdout_confusion_matrix.png"
)

print("\nSaved:")
print("outputs/reports/ucmerced_holdout_report.csv")
print("outputs/figures/ucmerced_holdout_confusion_matrix.png")