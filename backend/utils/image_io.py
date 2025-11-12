# backend/ml/utils/image_io.py
import cv2, numpy as np, os

def load_bgr(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)

def save_bgr(path, img):
    return cv2.imencode(os.path.splitext(path)[1], img)[1].tofile(path)
