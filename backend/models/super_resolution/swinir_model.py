# backend/models/super_resolution/swinir_model.py
import os
import torch
import cv2
import numpy as np
from typing import Tuple

# SwinIR backbone is in BasicSR
# pip install basicsr timm
try:
    from basicsr.archs.swinir_arch import SwinIR
except Exception as e:
    SwinIR = None

from ...utils.preprocessing import read_image, img2tensor, tensor2img
from ...utils.postprocessing import save_image_clipped

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "weights", "swinir")
DEFAULT_X4 = os.path.join(WEIGHTS_DIR, "SwinIR_SR_X4.pth")  # place weights here

def _build_swinir(scale: int = 4):
    # Typical tiny/medium SR config; adapt if your weights use a different config
    model = SwinIR(
        upscale=scale,
        in_chans=3,
        img_size=64,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6],
        embed_dim=60,
        num_heads=[6, 6, 6, 6],
        mlp_ratio=2,
        upsampler='pixelshuffle',
        resi_connection='1conv'
    )
    return model

@torch.no_grad()
def enhance(input_path: str, output_path: str, scale: int = 4,
            model_path: str = DEFAULT_X4, device: str = "cuda" if torch.cuda.is_available() else "cpu") -> Tuple[bool, str]:
    if SwinIR is None:
        return False, "BasicSR/SwinIR not installed. pip install basicsr timm"

    if not os.path.exists(model_path):
        return False, f"Missing SwinIR weights: {model_path}"

    img = read_image(input_path)  # BGR uint8
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = img2tensor(img)  # 1x3xHxW, float32, 0..1

    model = _build_swinir(scale).to(device)
    state = torch.load(model_path, map_location=device)
    # Handle typical key mismatch patterns
    state = state.get('params_ema', state.get('params', state))
    model.load_state_dict(state, strict=False)
    model.eval()

    out = model(tensor.to(device)).clamp(0, 1)
    out_img = tensor2img(out)  # HxWx3 RGB uint8
    out_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
    save_image_clipped(out_bgr, output_path)
    return True, "Enhanced with SwinIR"
