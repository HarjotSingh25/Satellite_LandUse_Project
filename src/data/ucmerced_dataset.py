from pathlib import Path

from PIL import Image

from torch.utils.data import Dataset
from torchvision import transforms


class UCMercedDataset(Dataset):

    def __init__(self, root_dir):

        self.root_dir = Path(root_dir)

        self.classes = sorted(
            [
                folder.name
                for folder in self.root_dir.iterdir()
                if folder.is_dir()
            ]
        )

        self.class_to_idx = {
            cls: idx
            for idx, cls in enumerate(self.classes)
        }

        self.images = []

        for cls in self.classes:

            folder = self.root_dir / cls

            extensions = [
                "*.jpg",
                "*.jpeg",
                "*.png",
                "*.tif",
                "*.tiff"
            ]

            for extension in extensions:

                for image in folder.glob(extension):

                    self.images.append(
                        (
                            image,
                            self.class_to_idx[cls]
                        )
                    )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_path, label = self.images[index]

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        return image, label, str(image_path)