import cv2
import numpy as np
import torch

from pathlib import Path

from PIL import Image

from torchvision import transforms

from pytorch_grad_cam import GradCAM

from pytorch_grad_cam.utils.image import show_cam_on_image

from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class GradCAMVisualizer:

    def __init__(
        self,
        model,
        device,
        output_dir="outputs/figures"
    ):

        self.device = device

        self.model = model.to(device)

        self.model.eval()

        self.target_layer = self.model.model.layer4[-1]

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def generate(
        self,
        image_source,
        output_name="gradcam.png"
    ):

        if isinstance(image_source, Image.Image):

            image = image_source.convert("RGB")

        else:

            image = Image.open(image_source).convert("RGB")

        rgb = np.array(
            image.resize((224, 224))
        ).astype(np.float32) / 255.0

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with GradCAM(
            model=self.model,
            target_layers=[self.target_layer]
        ) as cam:

            output = self.model(tensor)

            prediction = output.argmax().item()

            grayscale = cam(
                input_tensor=tensor,
                targets=[
                    ClassifierOutputTarget(prediction)
                ]
            )[0]

        visualization = show_cam_on_image(
            rgb,
            grayscale,
            use_rgb=True
        )

        save_path = self.output_dir / output_name

        cv2.imwrite(
            str(save_path),
            cv2.cvtColor(
                visualization,
                cv2.COLOR_RGB2BGR
            )
        )

        return (
            str(save_path),
            prediction,
            visualization
        )