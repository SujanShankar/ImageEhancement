import os
import cv2
import numpy as np
import torch
import traceback

# basicsr RRDB architecture import (requires basicsr)
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
except Exception as e:
    RRDBNet = None

# RealESRGANer
try:
    from realesrgan import RealESRGANer
except Exception:
    RealESRGANer = None


def upscale_realesrgan(input_path, output_path, scale, weights_dir=None):
    """
    Uses RealESRGANer + RRDBNet and explicit weight loading if possible.
    weights_dir should be folder containing 'RealSRGAN_final.pth'
    """
    weights_dir = weights_dir or os.path.join(os.path.dirname(__file__), "..", "..", "..", "weights", "realesrgan")
    weight = os.path.join(weights_dir, "RealSRGAN_final.pth")

    if not os.path.isfile(weight):
        return {"ok": False, "message": f"Missing weights: {weight}"}

    if RRDBNet is None or RealESRGANer is None:
        return {"ok": False, "message": "Required packages (basicsr/realesrgan) not installed."}

    # instantiate model architecture exactly as used for training
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                    num_block=23, num_grow_ch=32, scale=4)

    # load state dict safely with map_location
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        state = torch.load(weight, map_location=device)
        # If the saved file is dict with 'params' or contains 'state_dict', handle accordingly
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state)
    except Exception as e:
        # fallback: let RealESRGANer load the model_path internally (library handles mapping)
        # but still log the error
        msg = f"Failed to load state_dict into RRDBNet: {e}; will let RealESRGANer try."
        print(msg)
        print(traceback.format_exc())

    half = torch.cuda.is_available()

    upsampler = RealESRGANer(
        scale=4,
        model_path=weight,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=half
    )

    # Read input (Windows-safe)
    img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"ok": False, "message": "Failed to read input image"}

    try:
        out, _ = upsampler.enhance(img, outscale=int(scale))
    except RuntimeError as e:
        # OOM safeguard: try again with tiling
        try:
            upsampler.tile = 256
            out, _ = upsampler.enhance(img, outscale=int(scale))
        except Exception as e2:
            return {"ok": False, "message": f"ESRGAN failed: {str(e2)}"}

    ok = cv2.imencode(os.path.splitext(output_path)[1], out)[1].tofile(output_path)
    return {"ok": True, "message": f"Real-ESRGAN x{scale} completed"}
