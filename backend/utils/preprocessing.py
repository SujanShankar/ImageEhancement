# backend/utils/preprocessing.py
import cv2
import numpy as np
from PIL import Image
from typing import Tuple

def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img

def img2tensor(img_rgb: np.ndarray) -> "torch.Tensor":
    import torch
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float().unsqueeze(0) / 255.0
    return tensor

def tensor2img(t: "torch.Tensor") -> np.ndarray:
    import torch
    t = t.detach().clamp(0, 1).cpu().squeeze(0).numpy().transpose(1, 2, 0)
    t = (t * 255.0).round().astype(np.uint8)
    return t
