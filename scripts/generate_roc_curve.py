import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    roc_curve,
    auc
)

Path("outputs/figures").mkdir(
    parents=True,
    exist_ok=True
)

Path("outputs/reports").mkdir(
    parents=True,
    exist_ok=True
)

scores = pd.read_csv(
    "outputs/reports/cosine_similarity_scores.csv"
)

positive = scores["Same Class"].values
negative = scores["Different Class"].values

y_true = np.concatenate(

    [

        np.ones(len(positive)),
        np.zeros(len(negative))

    ]

)

y_score = np.concatenate(

    [

        positive,
        negative

    ]

)

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_score
)

roc_auc = auc(
    fpr,
    tpr
)

plt.figure(figsize=(7,7))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.4f}"
)

plt.plot(
    [0,1],
    [0,1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve for Change Detection")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "outputs/figures/roc_curve.png",
    dpi=300
)

pd.DataFrame({

    "AUC":[roc_auc]

}).to_csv(

    "outputs/reports/roc_metrics.csv",

    index=False

)

print("\nROC curve generated successfully.\n")

print(f"AUC : {roc_auc:.4f}")