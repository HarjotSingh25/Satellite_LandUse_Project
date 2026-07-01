import sys
import random
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.visualization.gradcam import GradCAMVisualizer

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = ResNet18Classifier()

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

dataset = Path("dataset/eurosat/2750")

images = list(dataset.glob("*/*.jpg"))

image = random.choice(images)

print("Image:", image)

visualizer = GradCAMVisualizer(
    model,
    device
)

output, prediction = visualizer.generate(
    str(image)
)

print("\nPrediction:", prediction)

print("Saved:", output)