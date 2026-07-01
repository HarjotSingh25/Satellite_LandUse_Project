import sys
from pathlib import Path
import random

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.models.resnet18_model import ResNet18Classifier
from src.change_detection.embedding_extractor import EmbeddingExtractor
from src.change_detection.image_embedding import ImageEmbeddingGenerator
from src.change_detection.change_detector import ChangeDetector


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

# ----------------------------------
# Load ResNet18
# ----------------------------------

model = ResNet18Classifier()

model.load_state_dict(
    torch.load(
        "outputs/models/resnet18_best.pt",
        map_location=device
    )
)

model.to(device)
model.eval()

extractor = EmbeddingExtractor(model)
extractor.to(device)

generator = ImageEmbeddingGenerator(
    extractor,
    device
)

detector = ChangeDetector(
    threshold=0.64
)

# ----------------------------------
# Collect all images
# ----------------------------------

dataset_path = Path("dataset/eurosat/2750")

images = list(dataset_path.glob("*/*.jpg"))

print(f"\nTotal Images Found : {len(images)}")

# ----------------------------------
# Test 1 : Same Image
# ----------------------------------

image1 = random.choice(images)
image2 = image1

embedding1 = generator.generate(str(image1))
embedding2 = generator.generate(str(image2))

result = detector.detect(
    embedding1,
    embedding2
)

print("\n==============================")
print("TEST 1 : SAME IMAGE")
print("==============================")

print("Image 1 :", image1)
print("Image 2 :", image2)

print(result)

# ----------------------------------
# Test 2 : Different Images
# ----------------------------------

image1 = random.choice(images)
image2 = random.choice(images)

while image1 == image2:
    image2 = random.choice(images)

embedding1 = generator.generate(str(image1))
embedding2 = generator.generate(str(image2))

result = detector.detect(
    embedding1,
    embedding2
)

print("\n==============================")
print("TEST 2 : RANDOM IMAGES")
print("==============================")

print("Image 1 :", image1)
print("Image 2 :", image2)

print(result)