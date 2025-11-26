import numpy as np
import cv2
import torch


def lab_to_bgr(L_tensor: torch.Tensor, ab_tensor: torch.Tensor):
    """
    Convert L and ab tensors back to BGR images.

    L_tensor:  [B,1,H,W] in 0..1
    ab_tensor: [B,2,H,W] roughly in [-1,1]

    Returns list of BGR uint8 images.
    """
    L = (L_tensor.detach().cpu().numpy() * 100.0).astype("uint8")
    ab = (ab_tensor.detach().cpu().numpy() * 128.0 + 128.0).astype("int16")


    B, _, H, W = L.shape
    outs = []
    for i in range(B):
        lab = np.zeros((H, W, 3), dtype="float32")
        lab[:, :, 0] = L[i, 0]
        lab[:, :, 1] = ab[i, 0]
        lab[:, :, 2] = ab[i, 1]

        lab_uint8 = lab.astype("uint8")
        bgr = cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2BGR)
        outs.append(bgr)

    return outs


def save_rgb(img_bgr, out_path: str):
    cv2.imwrite(out_path, img_bgr)


def print_ranges(L: torch.Tensor, ab: torch.Tensor, pred: torch.Tensor = None):
    """Small helper to inspect numeric ranges."""
    print("L min/max:", float(L.min()), float(L.max()))
    print("ab min/max:", float(ab.min()), float(ab.max()))
    if pred is not None:
        print("pred min/max:", float(pred.min()), float(pred.max()))
