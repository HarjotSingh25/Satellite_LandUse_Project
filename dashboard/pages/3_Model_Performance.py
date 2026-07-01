import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

dashboard_root = Path(__file__).resolve().parent.parent

if str(dashboard_root) not in sys.path:
    sys.path.insert(0, str(dashboard_root))

from utils import (
    load_csv
)

st.set_page_config(
    page_title="Model Performance",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Performance Dashboard")

st.markdown("""
Comprehensive evaluation of the trained satellite land-use classification models.
""")

st.divider()

# --------------------------------------------------------
# Load Reports
# --------------------------------------------------------

baseline_metrics = load_csv(
    "outputs/reports/baseline_metrics.csv"
)

resnet_metrics = load_csv(
    "outputs/reports/resnet18_metrics.csv"
)

# --------------------------------------------------------
# Select ResNet Metrics
# --------------------------------------------------------

metrics = resnet_metrics.iloc[0]

accuracy = float(metrics["Accuracy"]) * 100
precision = float(metrics["Precision"]) * 100
recall = float(metrics["Recall"]) * 100
f1 = float(metrics["F1 Score"]) * 100

# --------------------------------------------------------
# KPI Cards
# --------------------------------------------------------

st.header("📈 Overall Performance")

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Accuracy",
        f"{accuracy:.2f}%"
    )

with c2:
    st.metric(
        "Precision",
        f"{precision:.2f}%"
    )

with c3:
    st.metric(
        "Recall",
        f"{recall:.2f}%"
    )

c4, c5, c6 = st.columns(3)

with c4:
    st.metric(
        "F1 Score",
        f"{f1:.2f}%"
    )

with c5:
    st.metric(
        "Dataset",
        "EuroSAT"
    )

with c6:
    st.metric(
        "Model",
        "ResNet18"
    )

st.divider()

# --------------------------------------------------------
# Baseline vs ResNet18
# --------------------------------------------------------

st.header("⚖ Model Comparison")

comparison = pd.concat(

    [

        baseline_metrics.assign(
            Model="Baseline CNN"
        ),

        resnet_metrics.assign(
            Model="ResNet18"
        )

    ],

    ignore_index=True

)

st.dataframe(
    comparison,
    use_container_width=True
)

fig = px.bar(

    comparison,

    x="Model",

    y=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    barmode="group",

    title="Baseline CNN vs ResNet18"

)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

st.header("📉 Training Curves")

accuracy_curve = Path(
    "outputs/figures/accuracy_curve.png"
)

loss_curve = Path(
    "outputs/figures/loss_curve.png"
)

f1_curve = Path(
    "outputs/figures/f1_curve.png"
)

col1, col2 = st.columns(2)

with col1:

    st.subheader("Accuracy Curve")
    st.caption("Training and validation accuracy over epochs.")

    if accuracy_curve.exists():

        st.image(
            str(accuracy_curve),
            use_container_width=True
        )

    else:

        st.warning(
            "Accuracy curve not found."
        )

with col2:

    st.subheader("Loss Curve")
    st.caption("Training loss reduction during optimization.")

    if loss_curve.exists():

        st.image(
            str(loss_curve),
            use_container_width=True
        )

    else:

        st.warning(
            "Loss curve not found."
        )

st.subheader("F1 Score Curve")
st.caption("F1 Score progression throughout training.")

if f1_curve.exists():

    st.image(
        str(f1_curve),
        use_container_width=True
    )

else:

    st.warning(
        "F1 Score curve not found."
    )
    
st.divider()

st.header("🛰 EuroSAT Evaluation")

eurosat_cm = Path(
    "outputs/figures/resnet18_confusion_matrix.png"
)

eurosat_report = load_csv(
    "outputs/reports/resnet18_classification_report.csv"
)

left, right = st.columns([1,1])

with left:

    st.subheader("Confusion Matrix")

    if eurosat_cm.exists():

        st.image(
            str(eurosat_cm),
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix not found."
        )

with right:

    st.subheader("Classification Report")

    st.dataframe(
        eurosat_report,
        use_container_width=True
    )

st.divider()

st.header("🏙 UC Merced Holdout Evaluation")

uc_cm = Path(
    "outputs/figures/ucmerced_holdout_confusion_matrix.png"
)

uc_report = load_csv(
    "outputs/reports/ucmerced_holdout_report.csv"
)

left, right = st.columns([1,1])

with left:

    st.subheader("Confusion Matrix")

    if uc_cm.exists():

        st.image(
            str(uc_cm),
            use_container_width=True
        )

    else:

        st.warning(
            "Confusion matrix not found."
        )

with right:

    st.subheader("Classification Report")

    st.dataframe(
        uc_report,
        use_container_width=True
    )
    
st.divider()

st.header("📈 Change Detection Evaluation")

roc_curve = Path(
    "outputs/figures/roc_curve.png"
)

roc_metrics = load_csv(
    "outputs/reports/roc_metrics.csv"
)

threshold_search = load_csv(
    "outputs/reports/threshold_search.csv"
)

left, right = st.columns([2,1])

with left:

    st.subheader("ROC Curve")

    if roc_curve.exists():

        st.image(
            str(roc_curve),
            use_container_width=True
        )

    else:

        st.warning(
            "ROC curve not found."
        )

with right:

    auc = float(
        roc_metrics.iloc[0]["AUC"]
    )

    st.metric(
        "AUC Score",
        f"{auc:.4f}"
    )

    st.metric(
        "Operating Threshold",
        "0.64"
    )

    best = threshold_search.loc[
        threshold_search["Threshold"] == 0.64
    ]

    if not best.empty:

        st.metric(
            "Accuracy",
            f"{best.iloc[0]['Accuracy']*100:.2f}%"
        )

        st.metric(
            "Precision",
            f"{best.iloc[0]['Precision']*100:.2f}%"
        )

        st.metric(
            "Recall",
            f"{best.iloc[0]['Recall']*100:.2f}%"
        )

        st.metric(
            "F1 Score",
            f"{best.iloc[0]['F1']*100:.2f}%"
        )

st.info(
    """
The ROC curve evaluates the discriminative ability of the embedding-based
change detector. An AUC of 0.9719 demonstrates excellent separation between
changed and unchanged image pairs. Based on threshold optimization, a cosine
similarity threshold of 0.64 was selected as the operating point because it
provides a strong balance between precision and recall while maximizing the
overall F1 score.
    """
)
    
st.divider()

st.header("🚨 Error Analysis")

error_csv = load_csv(
    "outputs/reports/error_analysis.csv"
)

st.subheader("Misclassified Samples")

st.dataframe(
    error_csv,
    use_container_width=True
)

st.subheader("Top Misclassified Images")

image_columns = st.columns(5)

for i in range(5):

    image_path = Path(
        f"outputs/error_analysis/error_{i+1}.tif"
    )

    with image_columns[i]:

        if image_path.exists():

            st.image(
                str(image_path),
                caption=f"Error {i+1}",
                use_container_width=True
            )

        else:

            st.warning("Image not found.")

st.divider()

st.header("📥 Downloads")

download_left, download_right = st.columns(2)

with download_left:

    reports = [

        (
            "ResNet18 Classification Report",
            "outputs/reports/resnet18_classification_report.csv"
        ),

        (
            "Baseline Classification Report",
            "outputs/reports/baseline_classification_report.csv"
        ),

        (
            "UC Merced Holdout Report",
            "outputs/reports/ucmerced_holdout_report.csv"
        )

    ]

    for title, file_path in reports:

        path = Path(file_path)

        if path.exists():

            with open(path, "rb") as f:

                st.download_button(
                    label=f"⬇ {title}",
                    data=f,
                    file_name=path.name,
                    mime="text/csv"
                )

with download_right:

    error_file = Path(
        "outputs/reports/error_analysis.csv"
    )

    if error_file.exists():

        with open(error_file, "rb") as f:

            st.download_button(
                label="⬇ Error Analysis Report",
                data=f,
                file_name=error_file.name,
                mime="text/csv"
            )

    threshold_file = Path(
        "outputs/reports/threshold_search.csv"
    )

    if threshold_file.exists():

        with open(threshold_file, "rb") as f:

            st.download_button(
                label="⬇ Threshold Optimization",
                data=f,
                file_name=threshold_file.name,
                mime="text/csv"
            )
st.divider()

st.success(
    "✅ Satellite Land Use Classification project evaluation completed successfully."
)

st.info(
    """
This dashboard summarizes the complete project including:

• Model Training

• Land Use Classification

• Change Detection

• Explainable AI (Grad-CAM)

• Cross-Dataset Evaluation

• Error Analysis

• Performance Comparison
"""
)