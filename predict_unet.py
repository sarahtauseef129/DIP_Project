import torch
import cv2
import numpy as np
from unet_model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet()
model.load_state_dict(torch.load("output/unet_epoch_20.pth", map_location=device))
model.to(device)
model.eval()

# Load grayscale image
img = cv2.imread("data/train/img7.jpg", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (256,256)) / 255.0
L = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

with torch.no_grad():
    ab = model(L).cpu().squeeze(0).permute(1,2,0).numpy()
    ab = (ab * 128.0 + 128.0) # denormalize
    L = (L.cpu().squeeze(0).squeeze(0).numpy()*255).astype(np.uint8)
    lab = np.zeros((256,256,3), dtype=np.float32)
    lab[:,:,0] = L
    lab[:,:,1:] = ab
    lab = lab.astype(np.uint8)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    cv2.imwrite("result.png", rgb)
    print("Saved result.png")
