import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.data.dataloader import create_dataloaders
from src.evaluation.evaluate import evaluate_model
from src.evaluation.confusion_matrix import save_confusion_matrix

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

_, _, test_loader, _ = create_dataloaders()

model = ResNet18Classifier(num_classes=10)

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

class_names = [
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

cm = evaluate_model(
    model,
    test_loader,
    device,
    class_names,
    "resnet18"
)

save_confusion_matrix(
    cm,
    class_names,
    "resnet18"
)