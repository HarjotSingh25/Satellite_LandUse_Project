from pathlib import Path

import torch
import pandas as pd
from PIL import Image

from torchvision import transforms


class ErrorAnalyzer:

    def __init__(self, model, device):

        self.model = model.to(device)
        self.device = device

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485,0.456,0.406],
                std=[0.229,0.224,0.225]
            )
        ])

    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")

        x = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():

            output = self.model(x)

            probability = torch.softmax(
                output,
                dim=1
            )

            confidence, prediction = torch.max(
                probability,
                dim=1
            )

        return (
            prediction.item(),
            confidence.item()
        )