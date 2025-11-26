import torch
from unet_model import UNet

model = UNet()
x = torch.randn(1, 1, 256, 256)  # 1 grayscale image
y = model(x)

print("Output shape:", y.shape)
