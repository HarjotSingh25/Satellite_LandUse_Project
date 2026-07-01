import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.change_detection.threshold_calibration import ThresholdCalibrator


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device :", device)

model = ResNet18Classifier()

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

model.to(device)
model.eval()

calibrator = ThresholdCalibrator(
    model,
    device
)

best_threshold, best_f1, same_scores, different_scores = calibrator.calibrate()

print("\n==============================")
print("Threshold Optimization")
print("==============================")

print(f"Best Threshold : {best_threshold:.3f}")
print(f"Best F1 Score  : {best_f1:.4f}")

print(f"\nAverage Same-Class Similarity      : {sum(same_scores)/len(same_scores):.4f}")
print(f"Average Different-Class Similarity : {sum(different_scores)/len(different_scores):.4f}")