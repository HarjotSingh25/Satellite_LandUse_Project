import sys
from pathlib import Path
import random

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.change_detection.heatmap import ChangeHeatmap

dataset = Path("dataset/eurosat/2750")

images = list(dataset.glob("*/*.jpg"))

image1 = random.choice(images)
image2 = random.choice(images)

print("Image 1 :", image1)
print("Image 2 :", image2)

heatmap = ChangeHeatmap()

output = heatmap.generate(
    str(image1),
    str(image2)
)

print("\nHeatmap Saved At:")
print(output)