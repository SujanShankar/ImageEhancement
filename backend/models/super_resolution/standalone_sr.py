import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import traceback

def unsharp_mask(image: np.ndarray, sigma: float = 1.5, amount: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


# ---- RRDBNet / Blocks (same structure as training) ----
class ResidualDenseBlock_5C(nn.Module):
    def __init__(self, nf=64, gc=32, bias=True):
        super(ResidualDenseBlock_5C, self).__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super(RRDB, self).__init__()
        self.RDB1 = ResidualDenseBlock_5C(nf, gc)
        self.RDB2 = ResidualDenseBlock_5C(nf, gc)
        self.RDB3 = ResidualDenseBlock_5C(nf, gc)

    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4):
        super(RRDBNet, self).__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.ModuleList([RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = feat.clone()
        for block in self.body:
            body_feat = block(body_feat)
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ---- Upscaling functions ----
def upscale_standalone(input_path, output_path, scale, weights_dir, double_pass=False, tile_size=0):
    try:
        img = cv2.imdecode(np.fromfile(input_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return {"ok": False, "message": "Failed to read input image"}

        weight_path = os.path.join(weights_dir, "RealSRGAN_final.pth")
        if not os.path.isfile(weight_path):
            # fallback
            return upscale_opencv(img, output_path, scale)

        # Try neural upscaling using RRDBNet weights
        res = upscale_neural(img, output_path, scale, weight_path, tile_size=tile_size)
        if not res.get("ok"):
            return res

        if double_pass:
            inter = cv2.imdecode(np.fromfile(output_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            sharp = unsharp_mask(inter, sigma=1.2, amount=0.5)
            cv2.imencode(os.path.splitext(output_path)[1], sharp)[1].tofile(output_path)
            res["message"] += " + double-pass sharpen"

        return res
    except Exception as e:
        return {"ok": False, "message": f"Upscaling failed: {str(e)}"}


def upscale_opencv(img, output_path, scale):
    try:
        h, w = img.shape[:2]
        new_h, new_w = h * scale, w * scale
        upscaled = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        sharpened = unsharp_mask(upscaled, sigma=2.0, amount=1.5)
        ok = cv2.imencode(os.path.splitext(output_path)[1], sharpened)[1].tofile(output_path)
        if ok:
            return {"ok": True, "message": f"OpenCV upscaling x{scale} completed (Lanczos + sharpening)"}
        else:
            return {"ok": False, "message": "Failed to save output image"}
    except Exception as e:
        return {"ok": False, "message": f"OpenCV upscaling failed: {str(e)}"}


def upscale_neural(img, output_path, scale, weight_path, tile_size=0):
    try:
        # convert image to float tensor in CHW
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # create model with same architecture as training
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        # load weights
        state = torch.load(weight_path, map_location=device)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state)
        model.to(device)
        model.eval()

        # move tensor to device and run inference (tile handling can be added)
        img_tensor = img_tensor.to(device)
        with torch.no_grad():
            output = model(img_tensor)

        # clamp & convert back to BGR uint8
        output_np = (output.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        ok = cv2.imencode(os.path.splitext(output_path)[1], output_bgr)[1].tofile(output_path)
        if ok:
            return {"ok": True, "message": f"Neural upscaling x{scale} completed (RRDBNet)"}
        else:
            return {"ok": False, "message": "Failed to save output image"}
    except Exception as e:
        return {"ok": False, "message": f"Neural upscaling failed: {str(e)}\n{traceback.format_exc()}"}
