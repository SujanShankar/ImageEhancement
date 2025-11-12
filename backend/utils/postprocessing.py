# backend/utils/postprocessing.py
import os
import cv2
import numpy as np

def ensure_dir(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)

def save_image_clipped(img_bgr: np.ndarray, path: str):
    ensure_dir(path)
    img = np.clip(img_bgr, 0, 255).astype(np.uint8)
    ext = os.path.splitext(path)[1].lower()
    params = []
    if ext in [".jpg", ".jpeg"]:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    cv2.imwrite(path, img, params)
