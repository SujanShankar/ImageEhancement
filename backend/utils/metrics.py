# backend/utils/metrics.py
"""
Lightweight quality metrics for routing (Auto mode).
We keep it dependency-light for production. If you want true BRISQUE/NIQE,
you can integrate piq or imquality later.
"""
import cv2
import numpy as np
from typing import Dict

def brightness_mean(img_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return float(hsv[..., 2].mean())

def contrast_std(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(gray.std())

def sharpness_laplacian(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def quick_quality_profile(img_bgr: np.ndarray) -> Dict[str, float]:
    return {
        "brightness": brightness_mean(img_bgr),
        "contrast": contrast_std(img_bgr),
        "sharpness": sharpness_laplacian(img_bgr),
    }

def is_low_light(profile: Dict[str, float], brightness_thresh: float = 60.0, contrast_thresh: float = 32.0) -> bool:
    return profile["brightness"] < brightness_thresh or profile["contrast"] < contrast_thresh

def is_low_resolution(img_bgr: np.ndarray, min_side: int = 480) -> bool:
    h, w = img_bgr.shape[:2]
    return max(h, w) < min_side
