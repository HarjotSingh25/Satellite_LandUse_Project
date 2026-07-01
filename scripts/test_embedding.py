import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.change_detection.embedding_extractor import EmbeddingExtractor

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

model.to(device)

extractor = EmbeddingExtractor(model)

extractor.to(device)

dummy = torch.randn(
    4,
    3,
    224,
    224
).to(device)

embedding = extractor(dummy)

print("Embedding Shape :", embedding.shape)