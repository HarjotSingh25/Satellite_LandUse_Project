import torch
from torch.utils.data import random_split

SEED = 42

torch.manual_seed(SEED)


def split_dataset(dataset):

    total_size = len(dataset)

    train_size = int(total_size * 0.70)
    val_size = int(total_size * 0.15)
    test_size = total_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(SEED)
    )

    return train_dataset, val_dataset, test_dataset