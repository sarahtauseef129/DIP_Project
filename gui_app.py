import os
import tkinter as tk
from tkinter import filedialog, ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk
import torch

from unet_model import UNet


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join("output", "unet_epoch_20.pth")


def load_model():
    model = UNet(in_channels=1, out_channels=2)
    if os.path.exists(MODEL_PATH):
        state = torch.load(MODEL_PATH, map_location=DEVICE)
    else:
        state = torch.load(os.path.join("output", "unet_final.pth"), map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model


def colorize_with_model(model, gray_img, apply_contrast=False):
    """gray_img: uint8 grayscale image -> colorized BGR uint8."""
    img = gray_img
    if apply_contrast:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

    h, w = img.shape[:2]
    resized = cv2.resize(img, (256, 256)).astype("float32") / 255.0
    L = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        ab = model(L).cpu().squeeze(0).permute(1, 2, 0).numpy()
        ab = (ab * 128.0 + 128.0).astype("float32")


    L_lab = (L.cpu().squeeze().numpy() * 255.0).astype("float32")
    lab = np.zeros((256, 256, 3), dtype="float32")
    lab[:, :, 0] = L_lab
    lab[:, :, 1:] = ab

    lab_uint8 = lab.astype("uint8")
    bgr = cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2BGR)
    bgr = cv2.resize(bgr, (w, h))
    return bgr


def apply_palette(bgr_img, palette_name):
    # No pseudo-color: just show CNN output
    if palette_name == "CNN colors (no palette)":
        return bgr_img

    # 1) Convert CNN result to grayscale for palette input
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)

    # 2) Normalize contrast so palettes don’t look blown out
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    gray = gray.astype("uint8")

    # 3) Choose OpenCV colormap
    palette_map = {
        "JET": cv2.COLORMAP_JET,
        "HOT": cv2.COLORMAP_HOT,
        "COOL": cv2.COLORMAP_COOL,
        "AUTUMN": cv2.COLORMAP_AUTUMN,
        "BONE": cv2.COLORMAP_BONE,
    }
    cmap = palette_map.get(palette_name, cv2.COLORMAP_JET)

    # 4) Create pure pseudo-colored image
    colored = cv2.applyColorMap(gray, cmap)

    # 5) Blend pseudo-color with original CNN colors so it looks nicer
    #    (0.7 and 0.3 control strength: increase 0.7 to make palette stronger)
    blended = cv2.addWeighted(colored, 0.6, bgr_img, 0.4, 0)

    return blended




class ColorizationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Pseudo-Colorization using CNN")

        self.model = load_model()
        self.original_img = None
        self.result_img = None

        control_frame = tk.Frame(root)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        load_btn = tk.Button(control_frame, text="Upload Grayscale Image", command=self.load_image)
        load_btn.pack(side=tk.LEFT)

        tk.Label(control_frame, text="Color Palette:").pack(side=tk.LEFT, padx=(15, 5))

        self.palette_var = tk.StringVar(value="CNN colors (no palette)")
        palette_options = [
            "CNN colors (no palette)",
            "JET",
            "HOT",
            "COOL",
            "AUTUMN",
            "BONE",
        ]
        palette_menu = ttk.Combobox(
            control_frame,
            textvariable=self.palette_var,
            values=palette_options,
            state="readonly",
            width=22,
        )
        palette_menu.pack(side=tk.LEFT)
        palette_menu.bind("<<ComboboxSelected>>", lambda e: self.update_result())

        self.contrast_var = tk.BooleanVar(value=True)
        contrast_cb = tk.Checkbutton(
            control_frame,
            text="Apply contrast enhancement (CLAHE)",
            variable=self.contrast_var,
            command=self.update_result,
        )
        contrast_cb.pack(side=tk.LEFT, padx=(15, 0))

        display_frame = tk.Frame(root)
        display_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.left_label = tk.Label(display_frame)
        self.left_label.pack(side=tk.LEFT, expand=True)

        self.right_label = tk.Label(display_frame)
        self.right_label.pack(side=tk.LEFT, expand=True)

        self.left_photo = None
        self.right_photo = None

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Select grayscale image",
            filetypes=[("Images", "*.png;*.jpg;*.jpeg;*.bmp")],
        )
        if not path:
            return

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Error", "Could not load image.")
            return

        self.original_img = img
        self.show_left_image(img)
        self.update_result()

    def show_left_image(self, gray_img):
        h, w = gray_img.shape[:2]
        max_side = 320
        scale = min(max_side / max(h, w), 1.0)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(gray_img, (new_w, new_h))

        img_rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
        pil_img = Image.fromarray(img_rgb)
        self.left_photo = ImageTk.PhotoImage(pil_img)
        self.left_label.config(image=self.left_photo)

    def show_right_image(self, bgr_img):
        h, w = bgr_img.shape[:2]
        max_side = 320
        scale = min(max_side / max(h, w), 1.0)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(bgr_img, (new_w, new_h))

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        self.right_photo = ImageTk.PhotoImage(pil_img)
        self.right_label.config(image=self.right_photo)

    def update_result(self):
        if self.original_img is None:
            return

        colorized = colorize_with_model(self.model, self.original_img, self.contrast_var.get())
        palette_name = self.palette_var.get()
        pseudo_colored = apply_palette(colorized, palette_name)
        self.result_img = pseudo_colored
        self.show_right_image(pseudo_colored)


def main():
    root = tk.Tk()
    ColorizationGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
