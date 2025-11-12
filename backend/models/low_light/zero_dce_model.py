# backend/models/low_light/zero_dce_model.py
"""
Zero-DCE (Zero-Reference Deep Curve Estimation) – lightweight exposure correction.
Compact PyTorch implementation + loader for pre-trained weights.
This version is self-contained (no package-relative imports) and reads/writes with OpenCV.
Place the weight file at backend/models/low_light/weights/zerodce.pth
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from typing import Tuple

# Use weights located next to this module under low_light/weights
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
DEFAULT_WEIGHTS = os.path.join(WEIGHTS_DIR, "zerodce.pth")

class ZeroDCE(nn.Module):
    def __init__(self, channels=8):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)

        def conv(in_ch, out_ch):
            return nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=True)

        self.e1 = conv(3, channels); self.e2 = conv(channels, channels)
        self.e3 = conv(channels, channels); self.e4 = conv(channels, channels)
        self.e5 = conv(channels, channels); self.e6 = conv(channels, channels)
        self.e7 = conv(channels, 3 * 8)  # outputs 8 curve maps (R,G,B each)

    def forward(self, x):
        x_in = x
        x1 = self.relu(self.e1(x))
        x2 = self.relu(self.e2(x1))
        x3 = self.relu(self.e3(x2))
        x4 = self.relu(self.e4(x3))
        x5 = self.relu(self.e5(x4))
        x6 = self.relu(self.e6(x5))
        a = torch.tanh(self.e7(x6))  # [B, 24, H, W] -> 8 RGB curve maps
        # Apply 8 enhancement steps (Deep Curve Estimation)
        x = x_in
        for i in range(8):
            ai = a[:, 3*i:3*(i+1), :, :]
            x = x + ai * (x * (1 - x))
        return torch.clamp(x, 0, 1)

@torch.no_grad()
def enhance(input_path: str, output_path: str, device: str = "cpu",
            model_path: str = DEFAULT_WEIGHTS) -> Tuple[bool, str]:
    if not os.path.exists(model_path):
        return False, f"Missing Zero-DCE weights: {model_path}"

    # Read image (Windows-safe)
    img_bgr = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        return False, "Failed to read input image"
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).unsqueeze(0).to(device)

    net = ZeroDCE().to(device)
    state = torch.load(model_path, map_location=device)
    # allow common wrappers
    if isinstance(state, dict):
        for k in ("state_dict", "params", "params_ema", "model", "net", "weights"):
            if k in state and isinstance(state[k], dict):
                state = state[k]
                break
    # remove common prefixes
    if isinstance(state, dict):
        cleaned = {}
        for k, v in state.items():
            nk = k
            if nk.startswith("module."):
                nk = nk[len("module."):]
            if nk.startswith("model."):
                nk = nk[len("model."):]
            cleaned[nk] = v
        state = cleaned
    net.load_state_dict(state, strict=False)
    net.eval()

    out = net(tensor).squeeze(0).cpu().numpy().transpose(1, 2, 0)
    out = (out * 255.0).clip(0, 255).astype(np.uint8)
    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    # Save (Windows-safe)
    ok = cv2.imencode(os.path.splitext(output_path)[1], out_bgr)[1].tofile(output_path)
    if not ok:
        return False, "Failed to save output image"
    return True, "Zero-DCE enhancement completed"
