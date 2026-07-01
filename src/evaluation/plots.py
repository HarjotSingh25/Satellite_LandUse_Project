import matplotlib.pyplot as plt
from pathlib import Path


def plot_history(history):

    output_dir = Path("outputs/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    epochs = history["epoch"]

    # ---------------- Loss ----------------

    plt.figure(figsize=(8,5))

    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")

    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    plt.savefig(output_dir / "loss_curve.png")

    plt.close()

    # ---------------- Accuracy ----------------

    plt.figure(figsize=(8,5))

    plt.plot(epochs, history["accuracy"], marker="o")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.title("Validation Accuracy")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(output_dir / "accuracy_curve.png")

    plt.close()

    # ---------------- F1 ----------------

    plt.figure(figsize=(8,5))

    plt.plot(epochs, history["f1"], marker="o")

    plt.xlabel("Epoch")
    plt.ylabel("Macro F1 Score")

    plt.title("Validation F1 Score")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(output_dir / "f1_curve.png")

    plt.close()

    print("\nTraining plots saved successfully.")