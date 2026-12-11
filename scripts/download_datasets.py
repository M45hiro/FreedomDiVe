"""Download and organize standard image fusion benchmark datasets into data_bench/.

Supported datasets:
  - roadscene    : RoadScene Infrared-Visible Fusion (public GitHub mirror: hanna-xu/RoadScene)
  - mefb         : MEFB Multi-Exposure Image Fusion (public GitHub mirror: xingchenzhang/MEFB)
  - lytro_color  : Lytro Multi-Focus Image Fusion (20 color pairs, public GitHub mirror)

Expected output layout under --data_root (default: ./data_bench):
  data_bench/
    lytro_color/  lytro-01-A.jpg, lytro-01-B.jpg, ...
    mefb/         <scene>_A.{jpg,png}, <scene>_B.{jpg,png}, ...
    roadscene/    <name>_IR.jpg, <name>_VIS.jpg, ...

Usage:
    python scripts/download_datasets.py --dataset all
    python scripts/download_datasets.py --dataset roadscene --limit 52
    python scripts/download_datasets.py --verify
"""
import argparse
import concurrent.futures
import json
import os
import sys
import urllib.parse
import urllib.request
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from freedomdive.datasets import collect_benchmark_pairs


def _build_opener(proxy: str = None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "FreedomDiVe-Dataset-Downloader/3.0")]
    return opener


def _fetch_json(url: str, opener) -> dict:
    with opener.open(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_file(url: str, dst: str, opener, retries: int = 3) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    safe_url = urllib.parse.quote(url, safe=":/?=&%+-._~")
    tmp = dst + ".part"
    for attempt in range(retries):
        try:
            with opener.open(safe_url, timeout=45) as resp, open(tmp, "wb") as fp:
                fp.write(resp.read())
            if os.path.getsize(tmp) > 0:
                os.replace(tmp, dst)
                return True
        except Exception:
            if attempt == retries - 1:
                if os.path.exists(tmp):
                    os.remove(tmp)
                return False
    return False


def _run_downloads(tasks: list, proxy: str, workers: int, desc: str) -> int:
    opener = _build_opener(proxy)
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_download_file, url, dst, opener) for url, dst in tasks]
        for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=desc):
            if fut.result():
                ok += 1
    return ok


def download_roadscene(data_root: str, proxy: str = None, workers: int = 8, limit: int = 52):
    """Download RoadScene IR-VIS pairs from hanna-xu/RoadScene."""
    dst_dir = os.path.join(data_root, "roadscene")
    os.makedirs(dst_dir, exist_ok=True)
    opener = _build_opener(proxy)
    api = "https://api.github.com/repos/hanna-xu/RoadScene/contents/cropinfrared"
    entries = _fetch_json(api, opener)
    imgs = sorted(e["name"] for e in entries if e["name"].lower().endswith((".jpg", ".png")))
    if limit is not None and limit > 0:
        imgs = imgs[:limit]

    tasks = []
    for fname in imgs:
        stem = os.path.splitext(fname)[0]
        tasks.append((
            f"https://raw.githubusercontent.com/hanna-xu/RoadScene/master/cropinfrared/{fname}",
            os.path.join(dst_dir, f"{stem}_IR.jpg"),
        ))
        tasks.append((
            f"https://raw.githubusercontent.com/hanna-xu/RoadScene/master/crop_HR_visible/{fname}",
            os.path.join(dst_dir, f"{stem}_VIS.jpg"),
        ))
    ok = _run_downloads(tasks, proxy, workers, desc="RoadScene")
    print(f"RoadScene: downloaded/verified {ok}/{len(tasks)} files in {dst_dir}")


def download_mefb(data_root: str, proxy: str = None, workers: int = 8, limit: int = 22):
    """Download MEFB multi-exposure pairs from xingchenzhang/MEFB."""
    dst_dir = os.path.join(data_root, "mefb")
    os.makedirs(dst_dir, exist_ok=True)
    opener = _build_opener(proxy)
    tree = _fetch_json("https://api.github.com/repos/xingchenzhang/MEFB/git/trees/main?recursive=1", opener)
    by_scene = {}
    for item in tree.get("tree", []):
        p = item.get("path", "")
        if item.get("type") != "blob":
            continue
        if not p.lower().endswith((".jpg", ".png", ".bmp")):
            continue
        parts = p.split("/")
        if len(parts) >= 2 and parts[0].lower() in ("input", "dataset", "source", "mefb"):
            scene = parts[1]
            by_scene.setdefault(scene, []).append(p)

    scenes = sorted(s for s, files in by_scene.items() if len(files) >= 2)
    if limit is not None and limit > 0:
        scenes = scenes[:limit]

    tasks = []
    for scene in scenes:
        files = sorted(by_scene[scene])
        a_path, b_path = files[0], files[-1]
        ext_a = os.path.splitext(a_path)[1].lower()
        ext_b = os.path.splitext(b_path)[1].lower()
        tasks.append((
            f"https://raw.githubusercontent.com/xingchenzhang/MEFB/main/{a_path}",
            os.path.join(dst_dir, f"{scene}_A{ext_a}"),
        ))
        tasks.append((
            f"https://raw.githubusercontent.com/xingchenzhang/MEFB/main/{b_path}",
            os.path.join(dst_dir, f"{scene}_B{ext_b}"),
        ))
    ok = _run_downloads(tasks, proxy, workers, desc="MEFB")
    print(f"MEFB: downloaded/verified {ok}/{len(tasks)} files in {dst_dir}")


def download_lytro_color(data_root: str, proxy: str = None, workers: int = 8):
    """Download the 20 standard Lytro multi-focus color image pairs."""
    dst_dir = os.path.join(data_root, "lytro_color")
    os.makedirs(dst_dir, exist_ok=True)
    base_url = "https://raw.githubusercontent.com/sametaymaz/Multi-focus-Image-Fusion-Dataset/master/LytroDataset"
    tasks = []
    for i in range(1, 21):
        for suffix in ("A", "B"):
            fname = f"lytro-{i:02d}-{suffix}.jpg"
            tasks.append((f"{base_url}/{fname}", os.path.join(dst_dir, fname)))
    ok = _run_downloads(tasks, proxy, workers, desc="Lytro-Color")
    print(f"Lytro-Color: downloaded/verified {ok}/{len(tasks)} files in {dst_dir}")


def verify_datasets(data_root: str):
    print(f"Verifying datasets under {data_root}:")
    for name in ("lytro_color", "mefb", "roadscene"):
        pairs = collect_benchmark_pairs(data_root, name)
        status = "OK" if pairs else "MISSING"
        print(f"  - {name:<12}: {len(pairs):3d} pairs [{status}]")


def main():
    ap = argparse.ArgumentParser(description="Download and verify standard image fusion benchmarks.")
    ap.add_argument("--dataset", choices=["all", "lytro_color", "mefb", "roadscene"], default="all",
                    help="Which dataset to download")
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data_bench"),
                    help="Target directory for benchmark datasets")
    ap.add_argument("--roadscene_limit", type=int, default=52,
                    help="Number of RoadScene pairs to download (0 for all available)")
    ap.add_argument("--mefb_limit", type=int, default=22,
                    help="Number of MEFB scenes to download (0 for all available)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel download threads")
    ap.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"),
                    help="Optional HTTP/HTTPS proxy URL (e.g., http://127.0.0.1:7890)")
    ap.add_argument("--verify", action="store_true", help="Only verify existing datasets without downloading")
    args = ap.parse_args()

    if args.verify:
        verify_datasets(args.data_root)
        return

    targets = ["lytro_color", "mefb", "roadscene"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        try:
            if ds == "lytro_color":
                download_lytro_color(args.data_root, proxy=args.proxy, workers=args.workers)
            elif ds == "mefb":
                download_mefb(args.data_root, proxy=args.proxy, workers=args.workers, limit=args.mefb_limit)
            elif ds == "roadscene":
                download_roadscene(args.data_root, proxy=args.proxy, workers=args.workers, limit=args.roadscene_limit)
        except Exception as exc:
            print(f"[WARN] Failed to download {ds}: {exc}", file=sys.stderr)
            print("       Please verify internet/proxy access or place files manually per README.md.", file=sys.stderr)

    print()
    verify_datasets(args.data_root)


if __name__ == "__main__":
    main()
