import torch
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingExtractor(nn.Module):

    def __init__(self, model):

        super().__init__()

        self.features = nn.Sequential(
            *list(model.model.children())[:-1]
        )

    def forward(self, x):

        embedding = self.features(x)

        embedding = torch.flatten(
            embedding,
            start_dim=1
        )

        embedding = F.normalize(
            embedding,
            p=2,
            dim=1
        )

        return embedding