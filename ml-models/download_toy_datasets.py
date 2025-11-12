import os, zipfile, io
from urllib.request import urlopen

DATASETS = {
    # Small public samples; replace with your own as needed
    "sr_toy": "https://github.com/ascust/ai-toy-assets/releases/download/v0.1/sr_toy.zip",
    "llie_toy": "https://github.com/ascust/ai-toy-assets/releases/download/v0.1/llie_toy.zip",
}

def fetch_zip(url: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    print(f"Downloading {url} ...")
    with urlopen(url) as resp:
        zbytes = resp.read()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        zf.extractall(out_dir)
    print(f"Extracted to {out_dir}")

if __name__ == "__main__":
    fetch_zip(DATASETS["sr_toy"], os.path.join("data", "sr"))
    fetch_zip(DATASETS["llie_toy"], os.path.join("data", "llie"))
    print("Done.")


