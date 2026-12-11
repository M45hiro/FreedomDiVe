"""Quantitative evaluation CLI for FreedomDiVe across clean and noisy fusion benchmarks.

Supports:
  1. End-to-end inference + evaluation on Lytro-Color, MEFB, RoadScene (or all three).
  2. Standalone evaluation of a pre-computed directory of fused images (--fused_dir).
  3. Noisy-sensor stress evaluation (--noisy_sigma 25.0) reporting PSNR vs clean reference
     and residual MAD noise level alongside standard fusion metrics (SCD, AG, EN, SD, SF,
     Qabf, MI, VIFF, CF).

Examples:
    # Run inference and evaluate across all three benchmarks
    python scripts/evaluate.py --dataset all --save_dir ./outputs/eval

    # Evaluate on RoadScene with synthetic sensor noise (sigma = 25/255)
    python scripts/evaluate.py --dataset roadscene --noisy_sigma 25.0

    # Evaluate an existing folder of fused images
    python scripts/evaluate.py --dataset lytro_color --fused_dir ./outputs/lytro_color
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from freedomdive import FreedomDiVe, FreedomDiVeBase, create_adm_unet, estimate_noise_sigma
from freedomdive.datasets import collect_benchmark_pairs, load_pair_rgb
from freedomdive.metrics import evaluate_pair, metric_psnr, summarize_metrics

DEFAULT_MAX_SIDE = {
    "lytro_color": None,
    "mefb": 1024,
    "roadscene": 500,
}


def add_sensor_noise(a_u8: np.ndarray, b_u8: np.ndarray, seed: int, sigma_255: float) -> tuple:
    rng = np.random.RandomState(seed)
    an = np.clip(np.round(a_u8.astype(np.float32) + rng.randn(*a_u8.shape).astype(np.float32) * sigma_255), 0, 255).astype(np.uint8)
    bn = np.clip(np.round(b_u8.astype(np.float32) + rng.randn(*b_u8.shape).astype(np.float32) * sigma_255), 0, 255).astype(np.uint8)
    return an, bn


def _estimate_noise_255(img_u8: np.ndarray) -> float:
    t = torch.from_numpy(img_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return float(estimate_noise_sigma(t).item() * 255.0)


def _find_fused_file(fused_dir: str, stem: str) -> str:
    for cand in (f"{stem}.png", f"{stem}.jpg", f"{stem}_fused.png", f"{stem}_fused.jpg"):
        p = os.path.join(fused_dir, cand)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Could not locate fused image for '{stem}' in {fused_dir}")


def _fuse_pair(engine, a_u8: np.ndarray, b_u8: np.ndarray, device: torch.device, seed: int) -> tuple:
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
    ap = argparse.ArgumentParser(description="Quantitative Evaluation Suite for FreedomDiVe")
    ap.add_argument("--dataset", choices=["all", "lytro_color", "mefb", "roadscene"], default="all")
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data_bench"))
    ap.add_argument("--fused_dir", default=None, help="Evaluate pre-computed fused images instead of running inference")
    ap.add_argument("--save_dir", default=None, help="Optional directory to save fused outputs and metrics JSON")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "pretrained/256x256_diffusion_uncond.pt"))
    ap.add_argument("--mode", choices=["hetero", "homo"], default="hetero")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--noisy_sigma", type=float, default=0.0,
                    help="Optional additive Gaussian sensor noise std in [0, 255] (e.g., 25.0)")
    ap.add_argument("--max_side", type=int, default=None, help="Override default dataset max_side")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    datasets = ["lytro_color", "mefb", "roadscene"] if args.dataset == "all" else [args.dataset]
    if args.fused_dir and len(datasets) > 1:
        ap.error("--fused_dir can only be used with a single --dataset")

    engine = None
    device = torch.device(args.device if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    if args.fused_dir is None:
        model = create_adm_unet(args.ckpt, device=device)
        engine = (
            FreedomDiVe(model, device=device, ddim_steps=args.steps)
            if args.mode == "hetero"
            else FreedomDiVeBase(model, device=device, ddim_steps=args.steps)
        )

    summary = {}
    header = (
        f"{'Dataset':<13} {'Pairs':>5} {'Time':>6} {'SCD':>6} {'AG':>6} {'EN':>6} "
        f"{'SD':>6} {'SF':>6} {'Qabf':>7} {'MI':>6} {'VIFF':>7} {'CF':>6}"
    )
    if args.noisy_sigma > 0:
        header += f" {'PSNR':>7} {'Noise':>6}"
    print("\n" + header)
    print("-" * len(header))

    for ds in datasets:
        pairs = collect_benchmark_pairs(args.data_root, ds)
        if not pairs:
            print(f"{ds:<13}  [SKIPPED: no pairs found in {args.data_root}]")
            continue
        max_side = args.max_side if args.max_side is not None else DEFAULT_MAX_SIDE[ds]
        ds_save = os.path.join(args.save_dir, ds) if args.save_dir else None
        if ds_save:
            os.makedirs(ds_save, exist_ok=True)

        rows = []
        times = []
        for idx, (name, pa, pb) in enumerate(tqdm(pairs, desc=ds, leave=False)):
            a_u8, b_u8 = load_pair_rgb(pa, pb, max_side=max_side)
            if args.fused_dir is not None:
                fp = _find_fused_file(args.fused_dir, name)
                im = Image.open(fp).convert("RGB").resize((b_u8.shape[1], b_u8.shape[0]), Image.LANCZOS)
                f_u8 = np.asarray(im, dtype=np.uint8)
                dt = 0.0
            elif args.noisy_sigma > 0:
                ref_u8, _ = _fuse_pair(engine, a_u8, b_u8, device, seed=idx)
                an_u8, bn_u8 = add_sensor_noise(a_u8, b_u8, seed=10000 + idx, sigma_255=args.noisy_sigma)
                f_u8, dt = _fuse_pair(engine, an_u8, bn_u8, device, seed=idx)
            else:
                f_u8, dt = _fuse_pair(engine, a_u8, b_u8, device, seed=idx)

            if ds_save:
                Image.fromarray(f_u8).save(os.path.join(ds_save, f"{name}.png"))

            m = evaluate_pair(a_u8, b_u8, f_u8)
            m["name"] = name
            if args.noisy_sigma > 0 and args.fused_dir is None:
                m["PSNR"] = metric_psnr(f_u8, ref_u8)
                m["NoiseSig"] = _estimate_noise_255(f_u8)
            rows.append(m)
            times.append(dt)

        avg = summarize_metrics(rows)
        avg["time_s"] = float(np.mean(times))
        summary[ds] = avg

        line = (
            f"{ds:<13} {len(pairs):5d} {avg['time_s']:5.2f}s {avg['SCD']:6.3f} {avg['AG']:6.2f} "
            f"{avg['EN']:6.2f} {avg['SD']:6.2f} {avg['SF']:6.2f} {avg['Qabf']:7.4f} "
            f"{avg['MI']:6.3f} {avg['VIFF']:7.4f} {avg['CF']:6.1f}"
        )
        if args.noisy_sigma > 0 and "PSNR" in avg:
            line += f" {avg['PSNR']:6.2f}dB {avg['NoiseSig']:5.2f}"
        print(line)

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        out_json = os.path.join(args.save_dir, "eval_summary.json")
        with open(out_json, "w") as fp:
            json.dump(summary, fp, indent=2)
        print(f"\nSaved evaluation summary to {out_json}")


if __name__ == "__main__":
    main()
