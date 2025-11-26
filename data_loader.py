import os
from typing import List

import cv2
import torch
from torch.utils.data import Dataset


class ColorizationDataset(Dataset):
    """
    Reads colour images (from all subfolders), converts to Lab, and returns (L, ab) tensors.
    If use_clahe is True, a CLAHE contrast enhancement step is applied on the L channel.
    """
    def __init__(self, root_dir: str, use_clahe: bool = False):
        self.root_dir = root_dir

        # collect all image paths recursively
        self.files: List[str] = []
        for root, _, files in os.walk(root_dir):
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    self.files.append(os.path.join(root, f))

        self.files.sort()
        self.use_clahe = use_clahe
        self._clahe = None
        if use_clahe:
            self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img_path = self.files[idx]
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        img_bgr = cv2.resize(img_bgr, (256, 256))

        img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        L = img_lab[:, :, 0]
        ab = img_lab[:, :, 1:]

        if self._clahe is not None:
            L = self._clahe.apply(L)

        # normalise ranges for the network
        L_norm = L.astype("float32") / 255.0
        ab_norm = (ab.astype("float32") - 128.0) / 128.0  # approx [-1,1]

        L_tensor = torch.from_numpy(L_norm).unsqueeze(0)          # [1,H,W]
        ab_tensor = torch.from_numpy(ab_norm).permute(2, 0, 1)    # [2,H,W]

        return L_tensor, ab_tensor
