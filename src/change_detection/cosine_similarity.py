import torch
import torch.nn.functional as F


def calculate_cosine_similarity(
    embedding1,
    embedding2
):

    similarity = F.cosine_similarity(
        embedding1,
        embedding2,
        dim=1
    )

    return similarity.item()