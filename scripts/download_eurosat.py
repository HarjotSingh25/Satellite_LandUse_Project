from torchvision.datasets import EuroSAT
from pathlib import Path

download_dir = Path("dataset")

print("Downloading EuroSAT...")

dataset = EuroSAT(
    root=str(download_dir),
    download=True
)

print("\nDownload completed successfully!")
print(f"Total Images : {len(dataset)}")
print(f"Classes ({len(dataset.classes)}):")

for cls in dataset.classes:
    print(f" - {cls}")

print("\nDataset Location:")
print(download_dir.resolve())