import os
import cv2
import numpy as np
import subprocess
import shutil
from typing import Optional, Tuple

# Try importing RealESRGAN packages (these must be installed)
try:
    from realesrgan import RealESRGANer
    TORCH_REALESRGAN_AVAILABLE = True
except Exception:
    TORCH_REALESRGAN_AVAILABLE = False

# utils (adjust imports if your utils are in different paths)
from ...utils.preprocessing import read_image
from ...utils.postprocessing import save_image_clipped

# canonical weights dir used by all modules
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "weights", "realesrgan")
DEFAULT_WEIGHTS_X4 = os.path.join(WEIGHTS_DIR, "RealSRGAN_final.pth")


def _try_ncnn_binary(input_path: str, output_path: str, scale: int = 4) -> bool:
    """
    If `realesrgan-ncnn-vulkan` binary is available, prefer it.
    Returns True if executed successfully.
    """
    exe_name = "realesrgan-ncnn-vulkan.exe" if os.name == "nt" else "realesrgan-ncnn-vulkan"
    if not shutil.which(exe_name):
        return False

    cmd = [
        exe_name,
        "-i", input_path,
        "-o", output_path,
        "-s", str(scale),
        "-f", "png"  # keep colors consistent
    ]
    try:
        subprocess.run(cmd, check=True)
        return os.path.exists(output_path)
    except Exception:
        return False


def enhance(input_path: str, output_path: str, scale: int = 4, tile: int = 0,
            fp32: bool = False, model_path: Optional[str] = None) -> Tuple[bool, str]:
    """
    Super-resolution using RealESRGAN. Tries NCNN binary first, then PyTorch.
    Returns (success, message).
    """
    # 1) Try NCNN binary if present
    try:
        used_ncnn = _try_ncnn_binary(input_path, output_path, scale=scale)
        if used_ncnn:
            return True, "Enhanced with realesrgan-ncnn-vulkan"
    except Exception:
        pass

    # 2) Fallback to PyTorch RealESRGANer
    if not TORCH_REALESRGAN_AVAILABLE:
        return False, "realesrgan python package not installed and NCNN binary not found."

    model_path = model_path or DEFAULT_WEIGHTS_X4
    if not os.path.exists(model_path):
        return False, f"Missing weights: {model_path}"

    # Read image (BGR uint8)
    img = read_image(input_path)
    if img is None:
        return False, "Failed to read input image"

    # Prepare device and half-precision flag
    device = "cuda" if (cv2.cuda.getCudaEnabledDeviceCount() > 0 and not fp32) else "cpu"
    half = (device == "cuda") and not fp32

    # Initialize enhancer
    try:
        # If RealESRGANer accepts a model object, one can supply it.
        # The library can also load state from model_path directly.
        upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            tile=tile,
            tile_pad=10,
            pre_pad=0,
            half=half
        )
        output, _ = upsampler.enhance(img, outscale=scale)
    except Exception as e:
        return False, f"RealESRGAN inference failed: {e}"

    # Save output safely
    save_image_clipped(output, output_path)
    return True, "Enhanced with PyTorch RealESRGAN"
