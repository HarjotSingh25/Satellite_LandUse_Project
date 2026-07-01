import sys
import time
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.resnet18_model import ResNet18Classifier
from src.change_detection.embedding_extractor import EmbeddingExtractor
from src.change_detection.image_embedding import ImageEmbeddingGenerator


CLASS_NAMES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake"
]


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@st.cache_resource
def load_model():

    model = ResNet18Classifier()

    model.load_state_dict(
        torch.load(
            PROJECT_ROOT / "outputs/models/resnet18_best.pt",
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def predict_image(image: Image.Image):

    model = load_model()

    x = transform(image).unsqueeze(0).to(device)

    start = time.perf_counter()

    output = model(x)

    inference_time = (
        time.perf_counter() - start
    ) * 1000

    probabilities = torch.softmax(
        output,
        dim=1
    )[0]

    confidence, prediction = torch.max(
        probabilities,
        dim=0
    )

    top5 = torch.topk(
        probabilities,
        k=5
    )

    prediction_idx = prediction.item()

    top5_predictions = []

    for score, idx in zip(
        top5.values,
        top5.indices
    ):

        top5_predictions.append({

            "class":

            CLASS_NAMES[idx.item()],

            "confidence":

            float(score)

        })

    return {

        "prediction":

        prediction_idx,

        "prediction_name":

        CLASS_NAMES[prediction_idx],

        "confidence":

        float(confidence),

        "probabilities":

        probabilities.cpu().numpy(),

        "top5":

        top5_predictions,

        "model":

        "ResNet18 Transfer Learning",

        "device":

        str(device).upper(),

        "image_size":

        "224 × 224",

        "dataset":

        "EuroSAT",

        "inference_time":

        round(inference_time, 2)

    }
    
@st.cache_resource
def load_embedding_extractor():

    model = load_model()

    extractor = EmbeddingExtractor(model)

    extractor.to(device)

    extractor.eval()

    return extractor

@st.cache_resource
def load_embedding_generator():

    extractor = load_embedding_extractor()

    generator = ImageEmbeddingGenerator(
        extractor,
        device
    )

    return generator

import pandas as pd


def load_csv(path):

    return pd.read_csv(path)

from PIL import Image


def load_dashboard_image(path):

    return Image.open(path)