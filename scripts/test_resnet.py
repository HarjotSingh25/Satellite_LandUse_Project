import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier

model = ResNet18Classifier()

dummy = torch.randn(4,3,224,224)

output = model(dummy)

print(model)

print()

print("Output Shape :",output.shape)