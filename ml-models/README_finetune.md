## Fine-tuning guide (Super-Resolution and Low-Light Enhancement)

This repo ships with lightweight inference. To significantly boost quality, fine-tune task-specific models on your data. Below are practical, reproducible steps.

### 1) Environment
- Python 3.10+
- Create venv and install training deps:
```
python -m venv .venv
.venv/Scripts/activate  # Windows
pip install -U pip wheel
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python scikit-image tqdm tensorboard lpips piq lightning
```

### 2) Datasets
- Super-Resolution (SR): pairs of (LR, HR) images.
  - Generate LR via bicubic downscale from HR (x2/x3/x4) with JPEG noise variants.
  - Structure:
```
data/sr/
  train/
    HR/*.png
    LR_x4/*.png
  val/
    HR/*.png
    LR_x4/*.png
```
- Low-Light Enhancement (LLE): pairs (dark, reference) or unpaired.
  - If no reference, use Zero-DCE-style self-supervision.
```
data/llie/
  train/dark/*.jpg
  val/dark/*.jpg
  # optional: reference/*.jpg
```

### 3) Training scripts
- SR: `super_resolution/train_realesrgan_skeleton.py`
- LLE: `low_light_enhancement/train_zerodce_skeleton.py`

Run (examples):
```
# SR (x4) fine-tune for 200k iters
python ml-models/super_resolution/train_realesrgan_skeleton.py \
  --data_root data/sr --scale 4 --batch 8 --lr 2e-4 --steps 200000 \
  --save_dir runs/sr_x4 --pretrained backend/models/super_resolution/weights/RealESRGAN_x4plus.pth

# LLE (Zero-DCE-style) fine-tune
python ml-models/low_light_enhancement/train_zerodce_skeleton.py \
  --data_root data/llie --batch 16 --lr 1e-4 --epochs 50 --save_dir runs/llie
```

### 4) Evaluation and target metrics
- Report: PSNR/SSIM (SR paired), LPIPS (lower is better), NIQE/BRISQUE (lower is better), and internal brightness/contrast/sharpness deltas.
- Aim for: SR LPIPS < 0.25 on your validation, NIQE improvements > 20% over input; LLE brightness +25–50 with natural color shifts.

### 5) Export weights
- SR: copy best ckpt to `backend/models/super_resolution/weights/RealESRGAN_x4plus.pth` (or adjust path).
- LLE: export to `backend/models/low_light/weights/zerodce.pth` and wire a model loader (not included here; classic path remains fallback).

### 6) Practical recipes
- Data augmentation: random crops (128–256), flips/rotations, JPEG noise (q=60–95), slight color jitter.
- Mixed precision (AMP) speeds training on GPU.
- Tile-based validation for high-res samples.
- Early stopping by LPIPS/NIQE plateaus.

### 7) Hardware
- SR x4: 12–24GB GPU recommended; use tile-based training if limited.
- LLE self-supervised: 8–12GB GPU typically sufficient.

### 8) Integrate into app
- Replace weights and restart servers. The FastAPI endpoint already supports metrics to visualize gains in the UI.


