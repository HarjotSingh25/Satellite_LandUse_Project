import torch
import torch.nn as nn
import torch.optim as optim

from src.models.baseline_cnn import BaselineCNN
from src.data.dataloader import create_dataloaders
from src.training.trainer import Trainer
from src.evaluation.plots import plot_history

device = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("Device :", device)

train_loader, val_loader, _, _ = create_dataloaders()

model = BaselineCNN(num_classes=10)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=1e-3,
)

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    device=device,
    save_path="outputs/models/baseline_best.pt"
)

history = trainer.fit(epochs=10)
plot_history(history)

print("\nTraining Complete")