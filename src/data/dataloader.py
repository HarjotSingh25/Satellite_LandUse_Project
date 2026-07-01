from torch.utils.data import DataLoader

from src.data.dataset import load_eurosat
from src.data.dataset import load_ucmerced
from src.data.split_dataset import split_dataset

BATCH_SIZE = 32


def create_dataloaders():

    _, dataset = load_eurosat()

    train_dataset, val_dataset, test_dataset = split_dataset(dataset)

    uc_dataset = load_ucmerced()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    uc_loader = DataLoader(
        uc_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    return train_loader, val_loader, test_loader, uc_loader