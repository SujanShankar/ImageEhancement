# backend/models/super_resolution/simple_sr.py
import cv2
import numpy as np
import os

def upscale_simple(input_path, output_path, scale):
    """
    Simple upscaling using OpenCV's INTER_CUBIC interpolation
    This is a fallback when RealESRGAN is not available
    """
    try:
        # Read input image
        img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "message": "Failed to read input image"}
        
        # Get original dimensions
        h, w = img.shape[:2]
        new_h, new_w = h * scale, w * scale
        
        # Upscale using cubic interpolation
        upscaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        
        # Apply slight sharpening
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        # Save output
        ok = cv2.imencode(os.path.splitext(output_path)[1], sharpened)[1].tofile(output_path)
        
        if ok:
            return {"ok": True, "message": f"Simple upscaling x{scale} completed (OpenCV INTER_CUBIC)"}
        else:
            return {"ok": False, "message": "Failed to save output image"}
            
    except Exception as e:
        return {"ok": False, "message": f"Simple upscaling failed: {str(e)}"}

def upscale_realesrgan_simple(input_path, output_path, scale, weights_dir):
    """
    Simplified RealESRGAN implementation that tries to use the library if available
    Falls back to simple upscaling if RealESRGAN fails
    """
    try:
        # Try to import RealESRGAN
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        
        # Choose x4 RRDBNet
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                        num_block=23, num_grow_ch=32, scale=4)
        weight = os.path.join(weights_dir, "RealSRGAN_final.pth")
        
        if not os.path.isfile(weight):
            return {"ok": False, "message": f"Missing weights: {weight}"}

        # Use CPU for inference
        upsampler = RealESRGANer(
            scale=4,
            model_path=weight,
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=False  # Use CPU
        )

        # Read input
        img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "message": "Failed to read input image"}

        # Process
        out, _ = upsampler.enhance(img, outscale=int(scale))
        
        # Save output
        ok = cv2.imencode(os.path.splitext(output_path)[1], out)[1].tofile(output_path)
        
        if ok:
            return {"ok": True, "message": f"RealESRGAN x{scale} completed"}
        else:
            return {"ok": False, "message": "Failed to save output image"}
            
    except ImportError:
        # Fallback to simple upscaling
        return upscale_simple(input_path, output_path, scale)
    except Exception as e:
        # Fallback to simple upscaling
        return upscale_simple(input_path, output_path, scale) 