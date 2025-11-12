# backend/models/low_light/retinex.py
"""
Classical Retinex (MSRCR) for low-light enhancement with color restoration.
No weights needed. Good as a fallback or pre/post step around Zero-DCE.
"""
import cv2
import numpy as np
from typing import Tuple
from ...utils.preprocessing import read_image
from ...utils.postprocessing import save_image_clipped

def _msrcr(bgr, sigma_list=(15, 80, 250), gain=1.0, offset=0.0, restore_factor=5.0, color_gain=2.0):
    img = bgr.astype(np.float32) + 1.0  # avoid log(0)
    img_log = np.log(img)
    base = np.zeros_like(img_log)

    for sigma in sigma_list:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        base += np.log(blur + 1.0)

    base /= len(sigma_list)
    msr = img_log - base  # multi-scale retinex

    # color restoration
    sum_rgb = np.sum(img, axis=2, keepdims=True)
    color = color_gain * (np.log(restore_factor * img) - np.log(sum_rgb))
    msrcr = gain * (msr * color) + offset

    # normalize to 0..255
    msrcr = msrcr - msrcr.min()
    msrcr = 255.0 * msrcr / msrcr.max()
    return np.clip(msrcr, 0, 255).astype(np.uint8)

def enhance(input_path: str, output_path: str) -> Tuple[bool, str]:
    bgr = read_image(input_path)
    out = _msrcr(bgr)
    save_image_clipped(out, output_path)
    return True, "Enhanced with Retinex (MSRCR)"
