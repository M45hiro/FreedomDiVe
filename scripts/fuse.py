"""Zero-shot task-free image fusion inference CLI for FreedomDiVe.

Supports both single-pair inference and batch directory/benchmark inference with a single
unified hyperparameter configuration (Table 1 of docs/FreedomDiVe_Methodology_v3.pdf).

Examples:
    # Single image pair
    python scripts/fuse.py --source1 path/to/A.jpg --source2 path/to/B.jpg --output fused.png

    # Batch inference on a standard benchmark dataset
    python scripts/fuse.py --dataset roadscene --data_root ./data_bench --out_dir ./outputs/roadscene --max_side 500

    # Batch inference on two aligned directories of matching filenames
    python scripts/fuse.py --dir_a ./my_ir --dir_b ./my_vis --out_dir ./outputs/custom
"""
import argparse
import os
import sys
import time
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from freedomdive import FreedomDiVe, FreedomDiVeBase, create_adm_unet
from freedomdive.datasets import collect_benchmark_pairs, load_pair_rgb


def fuse_one_pair(engine, a_u8: np.ndarray, b_u8: np.ndarray, device: torch.device, seed: int = 0) -> tuple:
    u = torch.from_numpy(a_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
    v = torch.from_numpy(b_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.time()
    out = engine.fuse(u, v)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = time.time() - t0
    f_u8 = ((out[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return f_u8, dt


def main():
    ap = argparse.ArgumentParser(description="FreedomDiVe Zero-Shot Task-Free Image Fusion Inference")
    # Single-pair inputs
    ap.add_argument("--source1", help="Path to source image A (e.g., IR / Near-focus / Under-exposed)")
    ap.add_argument("--source2", help="Path to source image B (e.g., VIS / Far-focus / Over-exposed)")
    ap.add_argument("--output", help="Output file path for single-pair mode")
    # Batch inputs
    ap.add_argument("--dataset", choices=["lytro_color", "mefb", "roadscene"],
                    help="Run batch inference on a standard benchmark under --data_root")
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data_bench"), help="Benchmark dataset root")
    ap.add_argument("--dir_a", help="Directory of source A images (matched by filename with --dir_b)")
    ap.add_argument("--dir_b", help="Directory of source B images (matched by filename with --dir_a)")
    ap.add_argument("--out_dir", help="Output directory for batch mode")
    ap.add_argument("--max_side", type=int, default=None, help="Optional maximum image side length")
    # Model & unified hyperparameters (Methodology v3 Table 1)
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "pretrained/256x256_diffusion_uncond.pt"))
    ap.add_argument("--mode", choices=["hetero", "homo"], default="hetero",
                    help="hetero: general heteroscedastic FreedomDiVe (default); homo: homoscedastic special case")
    ap.add_argument("--steps", type=int, default=20, help="Deterministic DDIM reverse steps")
    ap.add_argument("--t_start", type=int, default=360, help="Base Gaussian latent starting timestep")
    ap.add_argument("--t_release", type=int, default=20, help="Base uncertainty-masked release timestep")
    ap.add_argument("--omega_min", type=float, default=0.06, help="Minimum spatial DDPM prior weight")
    ap.add_argument("--omega_max", type=float, default=0.60, help="Maximum spatial DDPM prior weight")
    ap.add_argument("--seed", type=int, default=0, help="Random seed")
    ap.add_argument("--device", default="cuda", help="Compute device (e.g., cuda, cuda:0, cpu)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    model = create_adm_unet(args.ckpt, device=device)

    if args.mode == "hetero":
        engine = FreedomDiVe(
            model,
            device=device,
            ddim_steps=args.steps,
            t_start=args.t_start,
            t_release=args.t_release,
            omega_min=args.omega_min,
            omega_max=args.omega_max,
            verbose=bool(args.source1),
        )
    else:
        engine = FreedomDiVeBase(model, device=device, ddim_steps=args.steps, verbose=bool(args.source1))

    # Mode 1: Single pair
    if args.source1 and args.source2:
        if not args.output:
            ap.error("--output is required when using --source1 and --source2")
        a_u8, b_u8 = load_pair_rgb(args.source1, args.source2, max_side=args.max_side)
        f_u8, dt = fuse_one_pair(engine, a_u8, b_u8, device, seed=args.seed)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        Image.fromarray(f_u8).save(args.output)
        print(f"Saved {args.output} ({f_u8.shape[1]}x{f_u8.shape[0]}) in {dt:.2f}s")
        return

    # Mode 2: Batch benchmark or custom directories
    pairs = []
    if args.dataset:
        pairs = collect_benchmark_pairs(args.data_root, args.dataset)
    elif args.dir_a and args.dir_b:
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        files_a = sorted(f for f in os.listdir(args.dir_a) if f.lower().endswith(exts))
        for fname in files_a:
            pb = os.path.join(args.dir_b, fname)
            if os.path.exists(pb):
                pairs.append((os.path.splitext(fname)[0], os.path.join(args.dir_a, fname), pb))
    else:
        ap.error("Specify either (--source1 & --source2), --dataset, or (--dir_a & --dir_b).")

    if not args.out_dir:
        ap.error("--out_dir is required for batch inference")
    os.makedirs(args.out_dir, exist_ok=True)

    times = []
    for idx, (name, pa, pb) in enumerate(tqdm(pairs, desc="Fusing")):
        a_u8, b_u8 = load_pair_rgb(pa, pb, max_side=args.max_side)
        f_u8, dt = fuse_one_pair(engine, a_u8, b_u8, device, seed=args.seed + idx)
        Image.fromarray(f_u8).save(os.path.join(args.out_dir, f"{name}.png"))
        times.append(dt)

    print(f"Fused {len(pairs)} pairs into {args.out_dir} (avg {np.mean(times):.2f}s/pair).")


if __name__ == "__main__":
    main()
