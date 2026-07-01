import sys
import time
import json
from datetime import datetime
from pathlib import Path

import streamlit as st
from PIL import Image

dashboard_root = Path(__file__).resolve().parent.parent

if str(dashboard_root) not in sys.path:
    sys.path.insert(0, str(dashboard_root))

from utils import (
    predict_image,
    load_model,
    device
)

from src.visualization.gradcam import GradCAMVisualizer


st.set_page_config(
    page_title="Land Use Classification",
    page_icon="🛰️",
    layout="wide"
)

st.title("🛰️ Land Use Classification")

st.markdown(
    """
Upload a satellite image to classify its land-use category using the trained **ResNet18** model.
"""
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload Satellite Image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "tif",
        "tiff"
    ]
)

if uploaded_file is None:
    st.info("Please upload a satellite image.")
    st.stop()


# ----------------------------------------------------
# Create Output Directories
# ----------------------------------------------------

base_output = Path("outputs/dashboard_outputs")

upload_dir = base_output / "uploads"
gradcam_dir = base_output / "gradcam"
prediction_dir = base_output / "predictions"

upload_dir.mkdir(parents=True, exist_ok=True)
gradcam_dir.mkdir(parents=True, exist_ok=True)
prediction_dir.mkdir(parents=True, exist_ok=True)


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")


# ----------------------------------------------------
# Save Uploaded Image
# ----------------------------------------------------

image = Image.open(uploaded_file).convert("RGB")

upload_path = upload_dir / f"upload_{timestamp}.png"

image.save(upload_path)


# ----------------------------------------------------
# Load Model
# ----------------------------------------------------

model = load_model()

gradcam = GradCAMVisualizer(
    model=model,
    device=device,
    output_dir="outputs/dashboard_outputs/gradcam"
)


# ----------------------------------------------------
# Prediction
# ----------------------------------------------------

start = time.perf_counter()

result = predict_image(image)

total_time = (
    time.perf_counter() - start
) * 1000


# ----------------------------------------------------
# GradCAM
# ----------------------------------------------------

gradcam_filename = f"gradcam_{timestamp}.png"

gradcam_path, _, gradcam_image = gradcam.generate(
    image,
    output_name=gradcam_filename
)


# ----------------------------------------------------
# Save Prediction Report
# ----------------------------------------------------

prediction = {

    "prediction": result["prediction_name"],

    "confidence": round(
        result["confidence"] * 100,
        2
    ),

    "dataset": result["dataset"],

    "model": result["model"],

    "device": result["device"],

    "image_size": result["image_size"],

    "inference_time_ms": result["inference_time"],

    "pipeline_time_ms": round(
        total_time,
        2
    )

}

prediction_file = prediction_dir / f"prediction_{timestamp}.json"

with open(
    prediction_file,
    "w"
) as f:

    json.dump(
        prediction,
        f,
        indent=4
    )


# ----------------------------------------------------
# Layout
# ----------------------------------------------------

left, center, right = st.columns([1,1,1])

with left:

    st.subheader("Original Image")

    st.image(
        image,
        use_container_width=True
    )

with center:

    st.subheader("Grad-CAM")

    st.image(
        gradcam_image,
        use_container_width=True
    )

with right:

    st.subheader("Prediction")

    st.success("Prediction Completed")

    st.metric(
        "Predicted Class",
        result["prediction_name"]
    )

    st.metric(
        "Confidence",
        f"{result['confidence']*100:.2f}%"
    )

    st.metric(
        "Inference",
        f"{result['inference_time']} ms"
    )

    st.metric(
        "Pipeline",
        f"{total_time:.2f} ms"
    )

    st.metric(
        "Device",
        result["device"]
    )

st.subheader("📊 Top-5 Predictions")

for item in result["top5"]:

    col1, col2 = st.columns([3, 2])

    with col1:

        st.write(
            f"**{item['class']}**"
        )

    with col2:

        st.write(
            f"{item['confidence']*100:.2f}%"
        )

    st.progress(
        float(item["confidence"])
    )



st.divider()

st.header("📥 Downloads")

st.write(
    "Download the generated Grad-CAM visualization or the prediction report."
)
col1, col2 = st.columns(2)

with col1:

    with open(
        gradcam_path,
        "rb"
    ) as f:

        st.download_button(

            "⬇ Download Grad-CAM",

            data=f,

            file_name=gradcam_filename,

            mime="image/png"

        )

with col2:

    with open(
        prediction_file,
        "rb"
    ) as f:

        st.download_button(

            "⬇ Download Prediction Report",

            data=f,

            file_name=prediction_file.name,

            mime="application/json"

        )


st.success("Prediction completed successfully.")
