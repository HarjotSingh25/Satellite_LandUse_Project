import sys
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.change_detection.change_detector import ChangeDetector

embedding1 = torch.randn(1,512)

embedding2 = embedding1.clone()

embedding3 = torch.randn(1,512)

detector = ChangeDetector(
    threshold=0.90
)

print("Same Image")
print(detector.detect(
    embedding1,
    embedding2
))

print()

print("Different Image")
print(detector.detect(
    embedding1,
    embedding3
))
