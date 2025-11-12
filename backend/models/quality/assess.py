# backend/ml/quality/assess.py
import cv2
import numpy as np

def mean_brightness(gray):
    return float(np.mean(gray))

def variance_of_laplacian(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def decide_pipeline(image_path):
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return "sr"  # safe default

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    b = mean_brightness(gray)        # ~0..255
    blur = variance_of_laplacian(gray)

    # Heuristics:
    # - very dark → LLIE
    # - reasonably bright but small/soft → SR
    # - extremely blurry and low-res → SR
    # Tune thresholds with your data
    if b < 60:                        # dark
        return "llie"
    if min(h, w) < 512 or blur < 120: # small or soft
        return "sr"

    # default: SR (safer for general improvement)
    return "sr"
