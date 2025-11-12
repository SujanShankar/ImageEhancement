import os
import cv2
import torch
import torch.nn as nn
import numpy as np


class DCENet(nn.Module):
    """Minimal Zero-DCE style network: estimates enhancement curve parameters.
    Reference architecture (simplified) used in many Zero-DCE repos.
    """
    def __init__(self, channels: int = 32):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(3, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv5 = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.conv6 = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.conv7 = nn.Conv2d(channels * 2, 24, 3, 1, 1)  # 8 curves * 3 channels

    def forward(self, x):
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        x3 = self.relu(self.conv3(x2))
        x4 = self.relu(self.conv4(x3))
        x5 = self.relu(self.conv5(torch.cat([x3, x4], dim=1)))
        x6 = self.relu(self.conv6(torch.cat([x2, x5], dim=1)))
        x_r = torch.tanh(self.conv7(torch.cat([x1, x6], dim=1)))
        return x_r


@torch.no_grad()
def enhance_with_curves(x: torch.Tensor, x_r: torch.Tensor) -> torch.Tensor:
    """Apply 8 iterative enhancement curves as in Zero-DCE.
    x: BCHW in [0,1]
    x_r: BCHW with 24 channels (8*3)
    """
    b, c, h, w = x.shape
    r = torch.split(x_r, 3, dim=1)  # 8 tensors of shape Bx3xHxW
    out = x
    for i in range(8):
        out = out + r[i] * (out * (1 - out))
    return out.clamp(0, 1)


def _bgr_to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return t


def _tensor_to_bgr(t: torch.Tensor) -> np.ndarray:
    t = t.clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_rgb = (t * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def enhance_zero_dce(input_path: str, output_path: str, weights_dir: str) -> dict:
    """
    Run Zero-DCE low-light enhancement using trained weights at weights_dir/zerodce.pth.
    Returns { ok: bool, message: str }
    """
    try:
        weight_path = os.path.join(weights_dir, "zerodce.pth")
        if not os.path.isfile(weight_path):
            return {"ok": False, "message": f"Missing weights: {weight_path}"}

        img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "message": "Failed to read input image"}

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DCENet().to(device).eval()

        state = torch.load(weight_path, map_location=device)
        # common formats: raw state_dict, {'params':...}, {'state_dict':...}
        if isinstance(state, dict):
            for k in ("params", "params_ema", "state_dict", "model", "net", "weights"):
                if k in state and isinstance(state[k], dict):
                    state = state[k]
                    break
        # strip common prefixes like 'module.' or 'model.'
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
        load_res = model.load_state_dict(state, strict=False)
        # If almost nothing matched, fail loudly so caller can fallback
        total_keys = len(state.keys()) if isinstance(state, dict) else 0
        matched = total_keys - (len(load_res.missing_keys) if hasattr(load_res, 'missing_keys') else 0)
        if total_keys > 0 and matched / max(total_keys, 1) < 0.3:
            return {"ok": False, "message": "Zero-DCE weights incompatible with model architecture"}

        t = _bgr_to_tensor(img).to(device)
        x_r = model(t)
        out = enhance_with_curves(t, x_r)
        out_bgr = _tensor_to_bgr(out)
        ok = cv2.imencode(os.path.splitext(output_path)[1], out_bgr)[1].tofile(output_path)
        if ok:
            return {"ok": True, "message": "Zero-DCE enhancement completed"}
        return {"ok": False, "message": "Failed to save output image"}

    except Exception as e:
        return {"ok": False, "message": f"Zero-DCE failed: {str(e)}"}


