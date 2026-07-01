import os
import zipfile
import wget
from pathlib import Path

URL = "http://weegee.vision.ucmerced.edu/datasets/UCMerced_LandUse.zip"

DOWNLOAD_DIR = Path("dataset")
DOWNLOAD_DIR.mkdir(exist_ok=True)

ZIP_FILE = DOWNLOAD_DIR / "UCMerced_LandUse.zip"

print("Downloading UC Merced Land Use Dataset...")

if not ZIP_FILE.exists():
    wget.download(URL, str(ZIP_FILE))

print("\nExtracting dataset...")

with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
    zip_ref.extractall(DOWNLOAD_DIR)

print("\nDownload completed!")

dataset_path = DOWNLOAD_DIR / "UCMerced_LandUse" / "Images"

classes = sorted(
    [d.name for d in dataset_path.iterdir() if d.is_dir()]
)

print(f"\nTotal Classes : {len(classes)}")

for cls in classes:
    print(cls)

print("\nDataset Location:")
print(dataset_path.resolve())