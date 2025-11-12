import argparse, os
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm


class DarkDataset(torch.utils.data.Dataset):
    def __init__(self, root: str):
        self.dir = Path(root) / "train" / "dark"
        self.files = sorted([p for p in self.dir.glob("*.*")])
        self.tf = transforms.ToTensor()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = self.tf(Image.open(self.files[idx]).convert("RGB"))
        return img


class TinyDCE(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 3, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        a = self.net(x)  # enhancement map in [0,1]
        return torch.clamp(x + a, 0.0, 1.0), a


def exposure_control_loss(enhanced, mean_val=0.6):
    return torch.mean(torch.abs(torch.mean(enhanced, dim=(2,3), keepdim=True) - mean_val))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--save_dir", default="runs/llie")
    args = ap.parse_args()

    ds = DarkDataset(args.data_root)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyDCE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        pbar = tqdm(dl, desc=f"epoch {epoch+1}/{args.epochs}")
        for x in pbar:
            x = x.to(device)
            y, a = model(x)
            loss = exposure_control_loss(y, 0.6)
            opt.zero_grad()
            loss.backward()
            opt.step()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        torch.save(model.state_dict(), os.path.join(args.save_dir, f"tiny_dce_e{epoch+1}.pt"))

    print("Saved checkpoints")


if __name__ == "__main__":
    main()


