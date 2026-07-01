import torch
from PIL import Image
from torchvision import transforms


class ImageEmbeddingGenerator:

    def __init__(self, extractor, device):

        self.extractor = extractor
        self.device = device

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def generate(self, image_source):

        if isinstance(image_source, Image.Image):

            image = image_source.convert("RGB")

        else:

            image = Image.open(image_source).convert("RGB")

        image = self.transform(image)

        image = image.unsqueeze(0)

        image = image.to(self.device)

        with torch.no_grad():

            embedding = self.extractor(image)

        return embedding