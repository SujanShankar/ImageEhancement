# backend/ml_entry.py
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import argparse, json, os
from utils.image_io import load_bgr, save_bgr
from utils.metrics import quick_quality_profile
from models.quality.assess import decide_pipeline
from models.super_resolution.standalone_sr import upscale_standalone
from models.low_light.llie_classic import enhance_llie
from models.low_light.zero_dce import enhance_zero_dce
from models.low_light.zero_dce_model import enhance as enhance_zero_dce_model

def run_sr(input_path, output_path, scale, weights_dir, model, double=False, tile=0):
    # Prefer Real-ESRGAN if available and weights exist
    try:
        from models.super_resolution.realesrgan_infer import upscale_realesrgan
        import os
        weight_path = os.path.join(weights_dir, "RealESRGAN_x4plus.pth")
        if os.path.isfile(weight_path):
            res = upscale_realesrgan(input_path, output_path, scale, weights_dir)
            if res.get("ok"):
                return res
    except Exception:
        pass

    # Fallback to internal standalone (OpenCV + bicubic + optional sharpen)
    if model.lower() in ["realesrgan", "real-esrgan", "realesr", "auto", "sr"]:
        return upscale_standalone(input_path, output_path, scale, weights_dir, double_pass=double, tile_size=tile)
    else:
        return {"message": f"Unknown SR model '{model}' — defaulting to Real-ESRGAN",
                **upscale_standalone(input_path, output_path, scale, weights_dir, double_pass=double, tile_size=tile)}

def run_llie(input_path, output_path, model, denoise_strength: int = 7, clahe_clip: float = 3.0):
    """Low-light enhancement dispatcher.
    If model indicates Zero-DCE, load trained weights zerodce.pth; otherwise use classic pipeline.
    """
    m = (model or "").strip().lower()
    # Prefer Zero-DCE when requested
    if m in ["zero-dce", "zero-dce++", "zerodce", "zerodce++", "zero_dce", "zerodce_plus"]:
        # Prefer strict Zero-DCE model loader with trained weights (zerodce.pth)
        base_dir = os.path.dirname(__file__)
        weights_dir = os.path.join(base_dir, "models", "low_light", "weights")
        weights_path = os.path.join(weights_dir, "zerodce.pth")
        if os.path.isfile(weights_path):
            ok, msg = enhance_zero_dce_model(input_path, output_path, device="cuda" if False and os.path.exists("/dev/nvidia0") else "cpu", model_path=weights_path)
            if ok:
                return {"ok": True, "message": msg}
            # If strict model failed (shape/keys), fall back to robust loader
            res = enhance_zero_dce(input_path, output_path, weights_dir)
            if res.get("ok"):
                return res
            return {"ok": False, "message": msg}
        # No weights found -> fall back to classic
        return enhance_llie(input_path, output_path, method="retinex_clahe", denoise_strength=denoise_strength, clahe_clip=clahe_clip)

    # Classic LLIE using CLAHE + Retinex + denoise (robust, fast)
    method = "retinex_clahe" if m in ["retinex", "retinex_clahe", "retinexnet"] else "auto"
    return enhance_llie(input_path, output_path, method=method, denoise_strength=denoise_strength, clahe_clip=clahe_clip)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="auto", choices=["auto", "sr", "llie"])
    p.add_argument("--model", default="realesrgan")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--weights", default=os.path.join("models", "super_resolution", "weights"))
    # Optional tuning knobs (safe defaults)
    p.add_argument("--llie_denoise", type=int, default=7)
    p.add_argument("--llie_clahe", type=float, default=3.0)
    p.add_argument("--sr_double", action="store_true")
    p.add_argument("--sr_tile", type=int, default=0)
    args = p.parse_args()

    # Pre-quality (input)
    try:
        src_img = load_bgr(args.input)
        pre_quality = quick_quality_profile(src_img) if src_img is not None else {}
    except Exception:
        pre_quality = {}

    # AUTO: decide based on brightness/blur/size, but honor explicit model hints
    if args.task == "auto":
        model_hint = (args.model or "").strip().lower()
        if model_hint in ["zero-dce", "zero-dce++", "zerodce", "zerodce++", "zero_dce", "zerodce_plus"]:
            # Force LLIE with Zero-DCE when user explicitly picked it in the UI
            decision = "llie"
            result = run_llie(args.input, args.output, model=args.model, denoise_strength=args.llie_denoise, clahe_clip=args.llie_clahe)
            result["message"] = f"AUTO(HINT)→LLIE/Zero-DCE: {result.get('message','ok')}"
        else:
            decision = decide_pipeline(args.input)
            if decision == "llie":
                result = run_llie(args.input, args.output, model="retinex", denoise_strength=args.llie_denoise, clahe_clip=args.llie_clahe)
                result["message"] = f"AUTO→LLIE: {result.get('message','ok')}"
            else:
                result = run_sr(args.input, args.output, args.scale, args.weights, model="realesrgan", double=args.sr_double, tile=args.sr_tile)
                result["message"] = f"AUTO→SR: {result.get('message','ok')}"
    elif args.task == "sr":
        result = run_sr(args.input, args.output, args.scale, args.weights, args.model, double=args.sr_double, tile=args.sr_tile)
    else:  # llie
        result = run_llie(args.input, args.output, args.model, denoise_strength=args.llie_denoise, clahe_clip=args.llie_clahe)
    # Post-quality (output)
    try:
        out_img = load_bgr(args.output)
        post_quality = quick_quality_profile(out_img) if out_img is not None else {}
    except Exception:
        post_quality = {}

    payload = {
        **result,
        "metrics": {
            "pre": pre_quality,
            "post": post_quality
        },
        "decision": locals().get("decision", args.task)
    }

    print(json.dumps(payload, ensure_ascii=False))
