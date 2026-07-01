from src.change_detection.cosine_similarity import (
    calculate_cosine_similarity
)


class ChangeDetector:

    def __init__(
        self,
        threshold=0.64
    ):

        self.threshold = threshold

    def detect(
        self,
        embedding1,
        embedding2
    ):

        similarity = calculate_cosine_similarity(
            embedding1,
            embedding2
        )

        if similarity >= self.threshold:

            status = "No Change"

        else:

            status = "Changed"

        return {

            "similarity": similarity,

            "status": status

        }