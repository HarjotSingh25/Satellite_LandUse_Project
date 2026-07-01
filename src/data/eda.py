from pathlib import Path
import random

import matplotlib.pyplot as plt
from PIL import Image


class DatasetEDA:

    def __init__(self, dataset_path, dataset_name, output_dir):

        self.dataset_path = Path(dataset_path)
        self.dataset_name = dataset_name
        self.output_dir = Path(output_dir)

        self.figure_dir = self.output_dir / "figures"
        self.report_dir = self.output_dir / "reports"

        self.figure_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.classes = sorted(
            [folder.name for folder in self.dataset_path.iterdir() if folder.is_dir()]
        )

    def dataset_summary(self):

        counts = {}

        for cls in self.classes:
            counts[cls] = len(list((self.dataset_path / cls).glob("*")))

        total_images = sum(counts.values())

        report_path = self.report_dir / f"{self.dataset_name.lower()}_summary.txt"

        with open(report_path, "w") as f:

            f.write(f"{self.dataset_name} Dataset Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Classes : {len(self.classes)}\n")
            f.write(f"Images  : {total_images}\n\n")

            for cls in self.classes:
                f.write(f"{cls:<25}{counts[cls]}\n")

        print(f"Summary saved -> {report_path}")

        return counts

    def class_distribution(self, counts):

        plt.figure(figsize=(12, 6))

        plt.bar(counts.keys(), counts.values())

        plt.xticks(rotation=45, ha="right")

        plt.ylabel("Number of Images")

        plt.title(f"{self.dataset_name} Class Distribution")

        plt.tight_layout()

        save_path = self.figure_dir / f"{self.dataset_name.lower()}_distribution.png"

        plt.savefig(save_path)

        plt.close()

        print(f"Distribution saved -> {save_path}")

    def sample_images(self):

        fig, axes = plt.subplots(
            len(self.classes),
            5,
            figsize=(15, len(self.classes) * 2.4)
        )

        for row, cls in enumerate(self.classes):

            images = list((self.dataset_path / cls).glob("*"))

            samples = random.sample(images, 5)

            for col, img_path in enumerate(samples):

                img = Image.open(img_path)

                axes[row, col].imshow(img)

                axes[row, col].axis("off")

                if col == 0:
                    axes[row, col].set_ylabel(cls, fontsize=8)

        plt.tight_layout()

        save_path = self.figure_dir / f"{self.dataset_name.lower()}_samples.png"

        plt.savefig(save_path)

        plt.close()

        print(f"Samples saved -> {save_path}")

    def run(self):

        counts = self.dataset_summary()

        self.class_distribution(counts)

        self.sample_images()

        print(f"\nEDA completed for {self.dataset_name}")