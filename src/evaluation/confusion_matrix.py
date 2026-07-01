import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path


def save_confusion_matrix(
    cm,
    class_names,
    model_name
):

    Path("outputs/figures").mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(10,8))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        f"outputs/figures/{model_name}_confusion_matrix.png"
    )

    plt.close()
    