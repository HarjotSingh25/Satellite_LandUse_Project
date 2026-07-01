import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data.dataset import load_eurosat
from src.data.dataset import load_ucmerced


train_dataset, test_dataset = load_eurosat()
uc_dataset = load_ucmerced()

print("=" * 50)

print("EuroSAT")

print("=" * 50)

print("Training Images :", len(train_dataset))

print("Classes :", train_dataset.classes)

print()

print("=" * 50)

print("UC Merced")

print("=" * 50)

print("Images :", len(uc_dataset))

print("Classes :", uc_dataset.classes)