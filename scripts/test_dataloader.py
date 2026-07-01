import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from src.data.dataloader import create_dataloaders


def main():

    train_loader, val_loader, test_loader, uc_loader = create_dataloaders()

    print("=" * 50)
    print("Train Images :", len(train_loader.dataset))
    print("Validation Images :", len(val_loader.dataset))
    print("Test Images :", len(test_loader.dataset))
    print("UC Merced Images :", len(uc_loader.dataset))
    print("=" * 50)

    images, labels = next(iter(train_loader))

    print("Batch Shape :", images.shape)
    print("Labels Shape :", labels.shape)


if __name__ == "__main__":
    main()