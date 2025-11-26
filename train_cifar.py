import os
import numpy as np

from skimage.color import rgb2lab
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR10

from unet_model import UNet


class CIFARColorization(Dataset):
    """
    Dataset that takes CIFAR-10 RGB images and returns:
      - L channel (1 x H x W)
      - ab channels (2 x H x W)
    in LAB color space, normalized a bit.
    """

    def __init__(self, root: str, train: bool = True, image_size: int = 128):
        self.dataset = CIFAR10(root=root, train=train, download=True)
        self.image_size = image_size

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, _ = self.dataset[idx]   # PIL image, ignore class label

        # Resize to a slightly larger size so UNet has room to downsample/upsample
        img = img.resize((self.image_size, self.image_size))

        # Convert to numpy [0,1]
        img_np = np.array(img).astype("float32") / 255.0

        # RGB -> LAB
        lab = rgb2lab(img_np).astype("float32")

        # Separate channels
        L = lab[:, :, 0:1]   # shape (H, W, 1)
        ab = lab[:, :, 1:3]  # shape (H, W, 2)

        # Simple normalization
        L = L / 100.0        # L in [0,1]
        ab = ab / 128.0      # roughly [-1,1] → [-~1,~1]

        # Convert to torch tensors, channel-first
        L = torch.from_numpy(L).permute(2, 0, 1)   # (1, H, W)
        ab = torch.from_numpy(ab).permute(2, 0, 1) # (2, H, W)

        return L, ab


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
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # CIFAR-10 root directory (will be created automatically)
    data_root = "data/cifar10"

    # Our new dataset
    dataset = CIFARColorization(data_root, train=True, image_size=128)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2)

    # UNet model: 1 input channel (L), 2 output channels (ab)
    model = UNet(in_channels=1, out_channels=2).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    epochs = 10  # you can increase later if training is fast
    os.makedirs("output", exist_ok=True)

    for epoch in range(epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, criterion, device)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")
        torch.save(
            model.state_dict(),
            os.path.join("output", f"unet_epoch_{epoch + 1}.pth"),
        )

    # Final model
    torch.save(model.state_dict(), os.path.join("output", "unet_final.pth"))
    print("Training complete. Saved output/unet_final.pth")


if __name__ == "__main__":
    main()
