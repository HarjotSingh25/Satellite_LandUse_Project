import sys
from pathlib import Path
from datetime import datetime

import streamlit as st
from PIL import Image

dashboard_root = Path(__file__).resolve().parent.parent

if str(dashboard_root) not in sys.path:
    sys.path.insert(0, str(dashboard_root))

from utils import (
    load_embedding_generator
)

from src.change_detection.change_detector import ChangeDetector


st.set_page_config(
    page_title="Change Detection",
    page_icon="🔄",
    layout="wide"
)

st.title("🔄 Satellite Change Detection")

st.markdown("""
Compare two satellite images using deep feature embeddings extracted from the trained **ResNet18** model.
""")

st.divider()

# -------------------------------------------------------
# Output Folders
# -------------------------------------------------------

base_output = Path(
    "outputs/dashboard_outputs/change_detection"
)

upload_dir = base_output / "uploads"
report_dir = base_output / "reports"

upload_dir.mkdir(
    parents=True,
    exist_ok=True
)

report_dir.mkdir(
    parents=True,
    exist_ok=True
)

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

# -------------------------------------------------------
# Load Models
# -------------------------------------------------------

generator = load_embedding_generator()

detector = ChangeDetector(
    threshold=0.64
)

# -------------------------------------------------------
# Upload Images
# -------------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    before_file = st.file_uploader(
        "Upload Before Image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "tif",
            "tiff"
        ],
        key="before"
    )

with col2:

    after_file = st.file_uploader(
        "Upload After Image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "tif",
            "tiff"
        ],
        key="after"
    )

if before_file is None or after_file is None:

    st.info(
        "Please upload both satellite images."
    )

    st.stop()

# -------------------------------------------------------
# Save Uploaded Images
# -------------------------------------------------------

before_image = Image.open(
    before_file
).convert("RGB")

after_image = Image.open(
    after_file
).convert("RGB")

before_path = (
    upload_dir /
    f"before_{timestamp}.png"
)

after_path = (
    upload_dir /
    f"after_{timestamp}.png"
)

before_image.save(before_path)

after_image.save(after_path)

# -------------------------------------------------------
# Preview Images
# -------------------------------------------------------

left, right = st.columns(2)

with left:

    st.subheader("Before Image")

    st.image(
        before_image,
        use_container_width=True
    )

with right:

    st.subheader("After Image")

    st.image(
        after_image,
        use_container_width=True
    )

st.divider()

# -------------------------------------------------------
# Change Detection
# -------------------------------------------------------

import time

start = time.perf_counter()

embedding_before = generator.generate(
    before_image
)

embedding_after = generator.generate(
    after_image
)

result = detector.detect(
    embedding_before,
    embedding_after
)

pipeline_time = (
    time.perf_counter() - start
) * 1000

similarity = float(
    result["similarity"]
)

status = result["status"]

threshold = detector.threshold


# -------------------------------------------------------
# Detection Results
# -------------------------------------------------------

st.header("📊 Detection Results")

m1, m2, m3, m4 = st.columns(4)

with m1:

    st.metric(
        "Similarity",
        f"{similarity:.4f}"
    )

with m2:

    st.metric(
        "Threshold",
        f"{threshold:.2f}"
    )

with m3:

    if status == "No Change":

        st.success("🟢 No Change")

    else:

        st.error("🔴 Changed")

with m4:

    st.metric(
        "Pipeline",
        f"{pipeline_time:.2f} ms"
    )

st.divider()


# -------------------------------------------------------
# Similarity Indicator
# -------------------------------------------------------

st.subheader("Similarity Score")

st.progress(
    min(similarity, 1.0)
)

st.write(
    f"Cosine Similarity : **{similarity:.4f}**"
)

# -------------------------------------------------------
# Save Detection Report
# -------------------------------------------------------

import json

report = {

    "before_image": str(before_path),

    "after_image": str(after_path),

    "similarity": round(
        similarity,
        4
    ),

    "threshold": threshold,

    "status": status,

    "pipeline_time_ms": round(
        pipeline_time,
        2
    ),

    "timestamp": timestamp

}

report_file = report_dir / f"change_detection_{timestamp}.json"

with open(
    report_file,
    "w"
) as f:

    json.dump(
        report,
        f,
        indent=4
    )


# -------------------------------------------------------
# Detection Summary
# -------------------------------------------------------

st.divider()

st.subheader("📋 Detection Summary")

summary_left, summary_right = st.columns([1, 1])

with summary_left:

    st.write(f"**Similarity Score:** {similarity:.4f}")

    st.write(f"**Threshold:** {threshold:.2f}")

    st.write(f"**Pipeline Time:** {pipeline_time:.2f} ms")

with summary_right:

    if status == "No Change":

        st.success("🟢 No Significant Change Detected")

    else:

        st.error("🔴 Significant Change Detected")


# -------------------------------------------------------
# Downloads
# -------------------------------------------------------

st.divider()

st.header("📥 Downloads")

st.write(
    "Download the generated change detection report."
)

with open(
    report_file,
    "rb"
) as f:

    st.download_button(

        label="⬇ Download Change Detection Report",

        data=f,

        file_name=report_file.name,

        mime="application/json"

    )


# -------------------------------------------------------
# Completion Message
# -------------------------------------------------------

st.success(
    "Change detection completed successfully."
)