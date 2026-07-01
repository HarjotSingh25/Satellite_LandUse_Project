from pathlib import Path

from torchvision.datasets import ImageFolder

from src.data.transforms import train_transform
from src.data.transforms import test_transform


EUROSAT_PATH = Path("dataset/eurosat/2750")
UCMERCED_PATH = Path("dataset/UCMerced/Images")


def load_eurosat():

    train_dataset = ImageFolder(
        root=EUROSAT_PATH,
        transform=train_transform
    )

    test_dataset = ImageFolder(
        root=EUROSAT_PATH,
        transform=test_transform
    )

    return train_dataset, test_dataset


def load_ucmerced():

    dataset = ImageFolder(
        root=UCMERCED_PATH,
        transform=test_transform
    )

    return dataset