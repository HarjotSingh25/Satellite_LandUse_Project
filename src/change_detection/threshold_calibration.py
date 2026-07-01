import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.change_detection.image_embedding import ImageEmbeddingGenerator
from src.change_detection.embedding_extractor import EmbeddingExtractor
from src.change_detection.cosine_similarity import calculate_cosine_similarity


class ThresholdCalibrator:

    def __init__(self, model, device):

        extractor = EmbeddingExtractor(model)
        extractor.to(device)
        extractor.eval()

        self.generator = ImageEmbeddingGenerator(
            extractor,
            device
        )

        self.dataset = Path("dataset/eurosat/2750")

        self.class_folders = sorted(
            [
                folder
                for folder in self.dataset.iterdir()
                if folder.is_dir()
            ]
        )

    def collect_scores(self, samples_per_class=20):

        same_scores = []
        different_scores = []

        for folder in self.class_folders:

            images = list(folder.glob("*.jpg"))

            if len(images) < 2:
                continue

            for _ in range(samples_per_class):

                img1, img2 = random.sample(images, 2)

                emb1 = self.generator.generate(str(img1))
                emb2 = self.generator.generate(str(img2))

                score = calculate_cosine_similarity(
                    emb1,
                    emb2
                )

                same_scores.append(score)

        for _ in range(samples_per_class * len(self.class_folders)):

            folder1, folder2 = random.sample(
                self.class_folders,
                2
            )

            img1 = random.choice(
                list(folder1.glob("*.jpg"))
            )

            img2 = random.choice(
                list(folder2.glob("*.jpg"))
            )

            emb1 = self.generator.generate(str(img1))
            emb2 = self.generator.generate(str(img2))

            score = calculate_cosine_similarity(
                emb1,
                emb2
            )

            different_scores.append(score)

        return same_scores, different_scores

    def calibrate(self, samples_per_class=20):

        same_scores, different_scores = self.collect_scores(
            samples_per_class
        )

        scores = same_scores + different_scores

        labels = (
            [1] * len(same_scores)
            +
            [0] * len(different_scores)
        )

        results = []

        best_threshold = None
        best_f1 = -1

        threshold = 0.30

        while threshold <= 1.00:

            predictions = [
                1 if score >= threshold else 0
                for score in scores
            ]

            accuracy = accuracy_score(
                labels,
                predictions
            )

            precision = precision_score(
                labels,
                predictions,
                zero_division=0
            )

            recall = recall_score(
                labels,
                predictions,
                zero_division=0
            )

            f1 = f1_score(
                labels,
                predictions,
                zero_division=0
            )

            results.append({
                "Threshold": round(threshold,3),
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1": f1
            })

            if f1 > best_f1:

                best_f1 = f1
                best_threshold = threshold

            threshold += 0.01

        Path("outputs/reports").mkdir(
            parents=True,
            exist_ok=True
        )

        pd.DataFrame(results).to_csv(
            "outputs/reports/threshold_search.csv",
            index=False
        )

        pd.DataFrame({
            "Same Class": same_scores,
            "Different Class": different_scores
        }).to_csv(
            "outputs/reports/cosine_similarity_scores.csv",
            index=False
        )

        return (
            best_threshold,
            best_f1,
            same_scores,
            different_scores
        )