"""Download the frozen pretrained unconditional ImageNet 256x256 ADM DDPM checkpoint.

Downloads OpenAI's official guided-diffusion checkpoint (`256x256_diffusion_uncond.pt`, ~2.1 GB),
used as the sole frozen generative prior in FreedomDiVe with zero fine-tuning.

Usage:
    python scripts/download_model.py
    python scripts/download_model.py --save_dir ./pretrained --proxy http://127.0.0.1:7890
"""
import argparse
import os
import sys
import urllib.request
from tqdm import tqdm

OFFICIAL_URL = (
    "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/"
    "256x256_diffusion_uncond.pt"
)
EXPECTED_MIN_BYTES = 2_000_000_000  # ~2.21 GB


def download_with_resume(url: str, dst_path: str, proxy: str = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    if os.path.exists(dst_path) and os.path.getsize(dst_path) >= EXPECTED_MIN_BYTES:
        print(f"Checkpoint already present and complete: {dst_path} ({os.path.getsize(dst_path) / 1e9:.2f} GB)")
        return

    part_path = dst_path + ".part"
    downloaded = os.path.getsize(part_path) if os.path.exists(part_path) else 0

    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)

    req = urllib.request.Request(url)
    if downloaded > 0:
        req.add_header("Range", f"bytes={downloaded}-")
        print(f"Resuming download from {downloaded / 1e6:.1f} MB...")
    else:
        print(f"Downloading OpenAI ADM 256x256 unconditional DDPM from:\n  {url}")

    with opener.open(req, timeout=60) as resp:
        total_hdr = resp.headers.get("Content-Length")
        total = int(total_hdr) + downloaded if total_hdr else None
        mode = "ab" if downloaded > 0 and resp.status == 206 else "wb"
        if mode == "wb":
            downloaded = 0

        with open(part_path, mode) as fp, tqdm(
            total=total,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="256x256_diffusion_uncond.pt",
        ) as pbar:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fp.write(chunk)
                pbar.update(len(chunk))

    size = os.path.getsize(part_path)
    if size < EXPECTED_MIN_BYTES:
        raise RuntimeError(f"Downloaded file appears truncated ({size} bytes). Re-run to resume.")

    os.replace(part_path, dst_path)
    print(f"Successfully downloaded checkpoint to: {dst_path} ({size / 1e9:.2f} GB)")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Download pretrained 256x256 unconditional ADM DDPM checkpoint.")
    ap.add_argument("--save_dir", default=os.path.join(root, "pretrained"), help="Destination directory")
    ap.add_argument("--url", default=OFFICIAL_URL, help="Checkpoint URL")
    ap.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"),
                    help="Optional HTTP/HTTPS proxy URL (e.g., http://127.0.0.1:7890)")
    args = ap.parse_args()

    dst = os.path.join(args.save_dir, "256x256_diffusion_uncond.pt")
    try:
        download_with_resume(args.url, dst, proxy=args.proxy)
    except Exception as exc:
        print(f"\nAutomatic download failed: {exc}", file=sys.stderr)
        print("You can download the checkpoint manually via:", file=sys.stderr)
        print(f"  curl -L -C - -o {dst} {args.url}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
