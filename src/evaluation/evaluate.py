import torch
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(
    model,
    loader,
    device,
    class_names,
    model_name
):

    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1).cpu()

            y_true.extend(labels.numpy())
            y_pred.extend(predictions.numpy())

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true,
        y_pred,
        average="macro"
    )
    recall = recall_score(
        y_true,
        y_pred,
        average="macro"
    )
    f1 = f1_score(
        y_true,
        y_pred,
        average="macro"
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    Path("outputs/reports").mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(report).transpose().to_csv(
        f"outputs/reports/{model_name}_classification_report.csv"
    )

    metrics = pd.DataFrame([{
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }])

    metrics.to_csv(
        f"outputs/reports/{model_name}_metrics.csv",
        index=False
    )

    print("\nEvaluation Results")
    print("------------------------------")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    return cm