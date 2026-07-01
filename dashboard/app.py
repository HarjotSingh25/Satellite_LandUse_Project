import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="Satellite Land Use Analysis",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

css = Path(__file__).parent / "style.css"

if css.exists():
    with open(css) as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

st.markdown("""
<div class="hero">
<h1>🛰️ Satellite Land Use Analysis System</h1>
<p>
Deep Learning based Satellite Image Classification,
Transfer Learning, Change Detection and Explainable AI
</p>
</div>
""", unsafe_allow_html=True)

st.success("👈 Use the sidebar to navigate through the dashboard.")

st.markdown("---")

st.subheader("Modules")

col1, col2, col3 = st.columns(3)

with col1:

    st.markdown("""
### 🛰 Land Use Classification

Upload a satellite image and classify its land-use category using the trained ResNet18 model.

Features

- Upload Image
- Classification
- Confidence Score
- Top-5 Predictions
- Grad-CAM Visualization
""")

with col2:

    st.markdown("""
### 🔄 Change Detection

Compare two satellite images and detect whether significant land-use change has occurred.

Features

- Upload Two Images
- Cosine Similarity
- Threshold Detection
- Change Status
- Heatmap
""")

with col3:

    st.markdown("""
### 📊 Model Performance

View all evaluation metrics generated during model training.

Includes

- Baseline CNN
- ResNet18
- EuroSAT Evaluation
- UC Merced Holdout
- Error Analysis
""")

st.markdown("---")

st.subheader("Project Overview")

st.write("""
This project implements an end-to-end Deep Learning pipeline
for satellite image analysis.

The system includes

- Baseline CNN
- Transfer Learning using ResNet18
- Explainable AI using Grad-CAM
- Cross Dataset Evaluation
- Image Change Detection
- UC Merced Holdout Evaluation
- Error Analysis
""")

st.markdown("---")

st.subheader("Project Statistics")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric(
        "Training Images",
        "27,000"
    )

with c2:
    st.metric(
        "Holdout Images",
        "2,100"
    )

with c3:
    st.metric(
        "Best Accuracy",
        "97.09%"
    )

with c4:
    st.metric(
        "Deep Learning Models",
        "2"
    )

st.markdown("---")

st.subheader("System Pipeline")

st.markdown("""
```text
EuroSAT Dataset
        │
        ▼
Baseline CNN
        │
        ▼
ResNet18 Transfer Learning
        │
        ▼
Land Use Classification
        │
        ├────────► Grad-CAM Explainability
        │
        ├────────► Change Detection
        │
        ▼
UC Merced Holdout Evaluation
        │
        ▼
Performance Dashboard
""")