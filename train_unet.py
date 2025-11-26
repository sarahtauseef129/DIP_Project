import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from unet_model import UNet
from data_loader import ColorizationDataset


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train one epoch and return average loss."""
    model.train()
    running_loss = 0.0
    num_samples = 0

    for L, ab in loader:
        L = L.to(device)
        ab = ab.to(device)

        optimizer.zero_grad()
        pred = model(L)
        loss = criterion(pred, ab)
        loss.backward()
        optimizer.step()

        batch_size = L.size(0)
        running_loss += loss.item() * batch_size
        num_samples += batch_size

    return running_loss / max(1, num_samples)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = "data/train/101_ObjectCategories"
    dataset = ColorizationDataset(data_root, use_clahe=True)
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)

    model = UNet(in_channels=1, out_channels=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    epochs = 5
    os.makedirs("output", exist_ok=True)

    for epoch in range(epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
        torch.save(model.state_dict(), os.path.join("output", f"unet_epoch_{epoch + 1}.pth"))

    torch.save(model.state_dict(), os.path.join("output", "unet_final.pth"))


if __name__ == "__main__":
    main()
