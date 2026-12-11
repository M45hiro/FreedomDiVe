"""Pure-Module Leave-One-Out Ablation Suite for FreedomDiVe++ (Multi-GPU Parallel).

Ablates strictly the proposed modules of FreedomDiVe++ one at a time across BOTH:
  A) Clean Standard Benchmarks:
     - Lytro-Color (Multi-Focus, 20 pairs, native 520x520)
     - MEFB        (Multi-Exposure, 22 pairs, native / max 1024px)
     - RoadScene   (Infrared-Visible, 52 pairs, standard 500px scale for aligned forward-diff AG)
  B) Realistic Noisy-Sensor Benchmarks (Gaussian sensor noise sigma=25/255 on both sources,
     evaluated against the underlying clean source pairs + PSNR vs clean FreedomDiVe++ reference).

Variants (9 total: Full runs first to cache clean refs, then 8 LOO variants run 1-per-GPU on GPUs 0..7):
  0: w/o Hetero. Precision     (equal 0.5/0.5 homoscedastic KL barycenter)
  1: w/o Guided Pyramid        (single-scale unguided Gaussian-smoothed precision)
  2: w/o Uncertainty Guidance  (uniform scalar prior_weight=0.14, no adaptive t_start/BayesShrink/conf-gate)
  3: w/o VP-Coupling           (independent-noise NCL mixing -> OOD variance collapse)
  4: w/o RM-DeGauss            (no Residual Multi-Scale De-Gaussianization)
  5: w/o RMS Contrast          (no RMS contrast harmonization)
  6: w/o Precision Chroma      (no YCbCr task-free precision chrominance)
  7: w/o Diffusion Prior       (prior_weight=0, t_start=0: strictly skips DDPM loop only)
  8: FreedomDiVe++ (Full)      (all proposed modules enabled)
"""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from freedomdive.core import FreedomDiVePlus
from freedomdive.precision import estimate_noise_sigma
from freedomdive.unet import create_adm_unet
from freedomdive.datasets import collect_benchmark_pairs, load_pair_rgb
from freedomdive.metrics import (
    metric_scd, metric_en, metric_sd, metric_sf,
    metric_qabf, metric_mi, metric_viff, metric_colorfulness, _to_gray_255,
)


def metric_ag_forward(f: np.ndarray) -> float:
    """Standard MATLAB forward-difference Average Gradient (aligned with Table 2 of FreedomDiVe.pdf)."""
    gf = _to_gray_255(f)
    dx = np.diff(gf, axis=1)[:-1, :]
    dy = np.diff(gf, axis=0)[:, :-1]
    return float(np.mean(np.sqrt((dx ** 2 + dy ** 2) / 2.0)))


def metric_psnr(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    mse = float(np.mean((a_u8.astype(np.float64) - b_u8.astype(np.float64)) ** 2))
    return float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-10)))


def metric_noise_sigma_255(f_u8: np.ndarray) -> float:
    t = torch.from_numpy(f_u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return float(estimate_noise_sigma(t).item() * 255.0)


def evaluate_aligned(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> dict:
    return {
        'SCD': metric_scd(a, b, f),
        'AG': metric_ag_forward(f),
        'EN': metric_en(f),
        'SD': metric_sd(f),
        'SF': metric_sf(f),
        'Qabf': metric_qabf(a, b, f),
        'MI': metric_mi(a, b, f),
        'VIFF': metric_viff(a, b, f),
        'CF': metric_colorfulness(f),
    }


VARIANTS = [
    ('wo_hetero_prec',     'w/o Hetero. Precision',    dict(use_hetero_precision=False)),
    ('wo_guided_pyr',      'w/o Guided Pyramid',       dict(use_guided_pyramid=False)),
    ('wo_uncertainty',     'w/o Uncertainty Guidance', dict(use_uncertainty_guidance=False, prior_weight=0.14, t_start=260, t_release=30)),
    ('wo_vp_coupling',     'w/o VP-Coupling',          dict(use_vp_coupling=False)),
    ('wo_rm_degauss',      'w/o RM-DeGauss',           dict(degauss_strength=0.0, detail_boost=0.0)),
    ('wo_rms_contrast',    'w/o RMS Contrast',         dict(contrast_harmonize=0.0)),
    ('wo_prec_chroma',     'w/o Precision Chroma',     dict(preserve_chroma=False, use_luma_diffusion=False)),
    ('wo_diff_prior',      'w/o Diffusion Prior',      dict(prior_weight=0.0, t_start=0)),
    ('full',               'FreedomDiVe++ (Full)',     dict()),
]

VISUAL_CASES = {
    'lytro_color': ['lytro-01', 'lytro-03', 'lytro-05'],
    'mefb': ['Balloons', 'Cave'],
    'roadscene': ['FLIR_08865', 'FLIR_04269', 'FLIR_00006'],
}

DATASETS = [
    ('lytro_color', None),
    ('mefb', 1024),
    ('roadscene', 500),
]

NOISE_SIGMA_255 = 25.0


def add_deterministic_noise(a_u8: np.ndarray, b_u8: np.ndarray, seed: int, sigma_255: float = NOISE_SIGMA_255):
    rng = np.random.RandomState(seed)
    an = np.clip(np.round(a_u8.astype(np.float32) + rng.randn(*a_u8.shape).astype(np.float32) * sigma_255), 0, 255).astype(np.uint8)
    bn = np.clip(np.round(b_u8.astype(np.float32) + rng.randn(*b_u8.shape).astype(np.float32) * sigma_255), 0, 255).astype(np.uint8)
    return an, bn


def run_single_variant(v_idx: int, gpu_id: int, out_dir: str):
    key, label, overrides = VARIANTS[v_idx]
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    ckpt = os.path.join(ROOT, 'pretrained/256x256_diffusion_uncond.pt')
    data_root = os.path.join(ROOT, 'data_bench')
    vis_dir = os.path.join(out_dir, 'visuals')
    vis_noisy_dir = os.path.join(out_dir, 'visuals_noisy')
    ref_dir = os.path.join(out_dir, 'clean_full_refs')
    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(vis_noisy_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)

    model = create_adm_unet(ckpt, device=device)
    kwargs = dict(
        device=device,
        ddim_steps=20,
        t_start=360,
        t_release=20,
        lambda_ncl=0.45,
        prior_weight=0.25,
        omega_min=0.06,
        omega_max=0.60,
        stochastic_gamma=0.20,
        degauss_strength=1.0,
        detail_boost=0.14,
        contrast_harmonize=0.70,
        sat_boost=1.12,
        use_uncertainty_guidance=True,
    )
    kwargs.update(overrides)
    engine = FreedomDiVePlus(model, **kwargs)

    result = {'key': key, 'label': label, 'datasets': {}, 'datasets_noisy': {}}

    for ds_name, max_side in DATASETS:
        pairs = collect_benchmark_pairs(data_root, ds_name)
        ds_ref_dir = os.path.join(ref_dir, ds_name)
        os.makedirs(ds_ref_dir, exist_ok=True)

        # 1. Clean benchmark evaluation
        rows_clean = []
        t_total = 0.0
        for idx, (name, pa, pb) in enumerate(pairs):
            a_u8, b_u8 = load_pair_rgb(pa, pb, max_side=max_side)
            u = torch.from_numpy(a_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
            v = torch.from_numpy(b_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
            torch.manual_seed(idx)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t0 = time.time()
            out = engine.fuse(u, v)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            t_total += time.time() - t0
            f_u8 = ((out[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            rows_clean.append(evaluate_aligned(a_u8, b_u8, f_u8))

            if key == 'full':
                Image.fromarray(f_u8).save(os.path.join(ds_ref_dir, f'{name}.png'))
            if name in VISUAL_CASES.get(ds_name, []):
                Image.fromarray(f_u8).save(os.path.join(vis_dir, f'{ds_name}__{name}__{key}.png'))
                if key == 'full':
                    Image.fromarray(a_u8).save(os.path.join(vis_dir, f'{ds_name}__{name}__srcA.png'))
                    Image.fromarray(b_u8).save(os.path.join(vis_dir, f'{ds_name}__{name}__srcB.png'))

        avg_c = {k: float(np.mean([r[k] for r in rows_clean])) for k in rows_clean[0]}
        avg_c['time_s'] = t_total / len(pairs)
        result['datasets'][ds_name] = avg_c
        print(
            f"[GPU{gpu_id} CLEAN] {label:<24} | {ds_name:<11} | "
            f"SCD={avg_c['SCD']:.3f} AG={avg_c['AG']:.2f} EN={avg_c['EN']:.2f} SD={avg_c['SD']:.2f} "
            f"SF={avg_c['SF']:.2f} Qabf={avg_c['Qabf']:.4f} VIFF={avg_c['VIFF']:.4f} CF={avg_c['CF']:.1f}",
            flush=True,
        )

        # 2. Noisy benchmark evaluation (sigma = 25/255 on both sources; evaluated vs CLEAN ground-truth!)
        rows_noisy = []
        for idx, (name, pa, pb) in enumerate(pairs):
            a_u8, b_u8 = load_pair_rgb(pa, pb, max_side=max_side)
            an_u8, bn_u8 = add_deterministic_noise(a_u8, b_u8, seed=10000 + idx)
            u = torch.from_numpy(an_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
            v = torch.from_numpy(bn_u8.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(device)
            torch.manual_seed(idx)
            out = engine.fuse(u, v)
            f_u8 = ((out[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

            m = evaluate_aligned(a_u8, b_u8, f_u8)
            ref_path = os.path.join(ds_ref_dir, f'{name}.png')
            ref_u8 = np.asarray(Image.open(ref_path).convert('RGB'), dtype=np.uint8)
            m['PSNR'] = metric_psnr(f_u8, ref_u8)
            m['NoiseSig'] = metric_noise_sigma_255(f_u8)
            rows_noisy.append(m)

            if name in VISUAL_CASES.get(ds_name, []):
                Image.fromarray(f_u8).save(os.path.join(vis_noisy_dir, f'{ds_name}__{name}__{key}.png'))
                if key == 'full':
                    Image.fromarray(an_u8).save(os.path.join(vis_noisy_dir, f'{ds_name}__{name}__srcA.png'))
                    Image.fromarray(bn_u8).save(os.path.join(vis_noisy_dir, f'{ds_name}__{name}__srcB.png'))

        avg_n = {k: float(np.mean([r[k] for r in rows_noisy])) for k in rows_noisy[0]}
        result['datasets_noisy'][ds_name] = avg_n
        print(
            f"[GPU{gpu_id} NOISY] {label:<24} | {ds_name:<11} | "
            f"PSNR={avg_n['PSNR']:.2f}dB SCD={avg_n['SCD']:.3f} AG={avg_n['AG']:.2f} "
            f"Qabf={avg_n['Qabf']:.4f} VIFF={avg_n['VIFF']:.4f} Noise={avg_n['NoiseSig']:.2f}",
            flush=True,
        )

    with open(os.path.join(out_dir, f'var_{v_idx:02d}_{key}.json'), 'w') as fp:
        json.dump(result, fp, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', type=int, default=None, help='Run single variant index')
    ap.add_argument('--gpu', type=int, default=0, help='GPU id for worker')
    ap.add_argument('--outdir', default=os.path.join(ROOT, 'experiments/ablation_v3'))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if args.worker is not None:
        run_single_variant(args.worker, args.gpu, args.outdir)
        return

    # Phase 1: Run Full (index 8) first on GPU 0 to populate clean_full_refs for noisy PSNR
    full_idx = len(VARIANTS) - 1
    print(f"Phase 1: Running FreedomDiVe++ (Full) on GPU 0 to cache clean references...", flush=True)
    rc = subprocess.call([sys.executable, __file__, '--worker', str(full_idx), '--gpu', '0', '--outdir', args.outdir])
    if rc != 0:
        raise RuntimeError(f'Full reference worker failed with exit code {rc}')

    # Phase 2: Run all 8 Leave-One-Out variants in parallel across GPUs 0..7!
    n_gpus = max(1, torch.cuda.device_count())
    print(f"Phase 2: Launching {full_idx} LOO ablation variants in parallel across {n_gpus} GPUs...", flush=True)
    procs = []
    for i in range(full_idx):
        gpu = i % n_gpus
        cmd = [sys.executable, __file__, '--worker', str(i), '--gpu', str(gpu), '--outdir', args.outdir]
        procs.append((i, subprocess.Popen(cmd)))

    for i, p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f'Worker {i} failed with exit code {rc}')

    merged = []
    for i, (key, _, _) in enumerate(VARIANTS):
        with open(os.path.join(args.outdir, f'var_{i:02d}_{key}.json')) as fp:
            merged.append(json.load(fp))
    with open(os.path.join(args.outdir, 'ablation_summary.json'), 'w') as fp:
        json.dump(merged, fp, indent=2)
    print(f'\nSaved complete Clean + Noisy leave-one-out ablation to {args.outdir}/ablation_summary.json', flush=True)


if __name__ == '__main__':
    main()
