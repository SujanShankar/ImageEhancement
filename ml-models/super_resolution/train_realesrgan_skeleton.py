import argparse, os, math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tqdm import tqdm


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, root: str, scale: int):
        self.hr_dir = Path(root) / "train" / "HR"
        self.lr_dir = Path(root) / "train" / f"LR_x{scale}"
        self.hr_files = sorted([p for p in self.hr_dir.glob("*.*")])
        self.scale = scale
        self.tf = transforms.Compose([
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.hr_files)

    def __getitem__(self, idx):
        hr_path = self.hr_files[idx]
        lr_path = (Path(self.lr_dir) / hr_path.name)
        hr = self.tf(Image.open(hr_path).convert("RGB"))
        lr = self.tf(Image.open(lr_path).convert("RGB"))
        return lr, hr


class TinySR(nn.Module):
    def __init__(self, scale: int):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=scale, mode="bicubic", align_corners=False),
            nn.Conv2d(64, 3, 3, 1, 1)
        )

    def forward(self, x):
        return self.upsample(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--save_dir", default="runs/sr")
    ap.add_argument("--pretrained", default=None)
    args = ap.parse_args()

    ds = SimpleDataset(args.data_root, args.scale)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinySR(args.scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()

    os.makedirs(args.save_dir, exist_ok=True)

    step = 0
    while step < args.steps:
        for lr_img, hr_img in dl:
            step += 1
            lr_img = lr_img.to(device)
            hr_img = hr_img.to(device)
            sr_img = model(lr_img)
            loss = loss_fn(sr_img, hr_img)
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % 100 == 0:
                print(f"step {step}/{args.steps} - L1 {loss.item():.4f}")
            if step % 1000 == 0:
                save_image(sr_img.clamp(0,1), os.path.join(args.save_dir, f"sr_step_{step}.png"))

            if step >= args.steps:
                break

    torch.save(model.state_dict(), os.path.join(args.save_dir, "tiny_sr.pt"))
    print("Saved checkpoint")


if __name__ == "__main__":
    main()


