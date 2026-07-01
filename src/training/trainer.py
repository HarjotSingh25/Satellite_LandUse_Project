import torch
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.evaluation.metrics import calculate_metrics


class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        save_path="outputs/models/model.pt"
    ):

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_path = save_path

        self.model.to(device)

    def train_one_epoch(self):

        self.model.train()

        running_loss = 0.0

        for images, labels in tqdm(self.train_loader):

            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            loss.backward()

            self.optimizer.step()

            running_loss += loss.item()

        return running_loss / len(self.train_loader)

    def validate(self):

        self.model.eval()

        running_loss = 0.0

        y_true = []
        y_pred = []

        with torch.no_grad():

            for images, labels in self.val_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)

                loss = self.criterion(outputs, labels)

                running_loss += loss.item()

                predictions = outputs.argmax(dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(predictions.cpu().numpy())

        metrics = calculate_metrics(y_true, y_pred)

        return running_loss / len(self.val_loader), metrics

    def fit(self, epochs):

        best_f1 = 0.0

        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "accuracy": [],
            "precision": [],
            "recall": [],
            "f1": [],
        }

        Path("outputs/models").mkdir(parents=True, exist_ok=True)
        Path("outputs/reports").mkdir(parents=True, exist_ok=True)

        for epoch in range(epochs):

            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"{'='*60}")

            train_loss = self.train_one_epoch()

            val_loss, metrics = self.validate()

            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["accuracy"].append(metrics["accuracy"])
            history["precision"].append(metrics["precision"])
            history["recall"].append(metrics["recall"])
            history["f1"].append(metrics["f1"])

            print(f"Train Loss : {train_loss:.4f}")
            print(f"Val Loss   : {val_loss:.4f}")
            print(f"Accuracy   : {metrics['accuracy']:.4f}")
            print(f"Precision  : {metrics['precision']:.4f}")
            print(f"Recall     : {metrics['recall']:.4f}")
            print(f"F1 Score   : {metrics['f1']:.4f}")

            if metrics["f1"] > best_f1:

                best_f1 = metrics["f1"]

                torch.save(
                    self.model.state_dict(),
                    self.save_path,
                )

                print("✅ Best model saved.")

        # -----------------------------------
        # Save Training History
        # -----------------------------------

        history_df = pd.DataFrame(history)

        history_path = self.save_path.replace(
         ".pt",
        "_history.csv"
        ).replace(
         "models",
    "reports"
    )

        history_df.to_csv(
            history_path,
            index=False,
        )

        print("\n" + "=" * 60)
        print("Training Finished Successfully")
        print("=" * 60)
        print(f"Best F1 Score : {best_f1:.4f}")
        print(f"Training History : {history_path}")
        print(f"Best Model : {self.save_path}")

        return history