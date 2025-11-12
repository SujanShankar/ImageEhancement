# backend/ml/models/low_light/llie_classic.py
import cv2, numpy as np, os

def _clahe_lab(bgr, clip=3.0, tile=(8,8)):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def _msrcr(bgr, sigma_list=(15, 80, 250), gain=5, offset=25):
    # multi-scale retinex with color restoration (simple variant)
    bgr = bgr.astype(np.float32) + 1.0
    log_img = np.log(bgr)
    msr = np.zeros_like(bgr)
    for sigma in sigma_list:
        blur = cv2.GaussianBlur(bgr, (0,0), sigma)
        msr += (log_img - np.log(blur + 1.0))
    msr /= len(sigma_list)

    # color restoration
    b, g, r = cv2.split(bgr)
    sum_ = b + g + r
    c = (np.log(125.0 * bgr) - np.log(sum_.reshape(*sum_.shape,1) + 1.0))
    msrcr = gain * c * msr + offset

    msrcr = np.clip(msrcr, 0, 255).astype(np.uint8)
    return msrcr

def _denoise(bgr, strength=7):
    return cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)

def enhance_llie(input_path, output_path, method="retinex_clahe", denoise_strength=7, clahe_clip=3.0):
    img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "message": "Failed to read input image"}

    # 1) Retinex for global illumination balance
    ret = _msrcr(img)

    # 2) CLAHE to boost local contrast
    loc = _clahe_lab(ret, clip=clahe_clip)

    # 3) Denoise a bit (low-light often noisy)
    out = _denoise(loc, strength=int(denoise_strength))

    # Save
    ok = cv2.imencode(os.path.splitext(output_path)[1], out)[1].tofile(output_path)
    return {"ok": True, "message": "LLIE (Retinex+CLAHE+denoise) completed"}
