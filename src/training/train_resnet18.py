import torch
import torch.nn as nn
import torch.optim as optim

from src.models.resnet18_model import ResNet18Classifier
from src.training.trainer import Trainer
from src.data.dataloader import create_dataloaders


device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device:", device)

train_loader, val_loader, _, _ = create_dataloaders()

model = ResNet18Classifier(num_classes=10)

criterion = nn.CrossEntropyLoss()

# -------------------------
# Stage 1
# -------------------------

print("\n" + "=" * 60)
print("Stage 1 : Feature Extraction")
print("=" * 60)

model.freeze_backbone()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    save_path="outputs/models/resnet18_best.pt"
)

trainer.fit(epochs=3)

# -------------------------
# Stage 2
# -------------------------

print("\n" + "=" * 60)
print("Stage 2 : Fine Tuning")
print("=" * 60)

model.unfreeze_last_layers()

trainer.optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)

trainer.fit(epochs=5)

print("\nResNet18 Training Completed.")