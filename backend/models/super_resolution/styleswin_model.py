# backend/models/super_resolution/styleswin_model.py
"""
Styleswin is primarily a GAN for high-res image generation. For SR, many forks
reuse SwinIR-like backbones. This wrapper keeps your API stable and currently
falls back to SwinIR unless you plug your own Styleswin SR weights & model.
"""
import os
from typing import Tuple
from .swinir_model import enhance as swinir_enhance

def enhance(input_path: str, output_path: str, scale: int = 4,
            model_path: str = None) -> Tuple[bool, str]:
    # TODO: replace with your dedicated StyleSwin-SR when weights are ready.
    ok, msg = swinir_enhance(input_path, output_path, scale=scale, model_path=model_path or "")
    if ok:
        return True, "Enhanced with StyleSwin (SwinIR fallback)"
    return False, "StyleSwin SR not configured and SwinIR fallback failed."
