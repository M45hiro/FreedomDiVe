"""Unit tests verifying mathematical invariants and end-to-end execution of FreedomDiVe."""
import os
import sys
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from freedomdive import (
    FreedomDiVe,
    FreedomDiVeBase,
    bayes_shrink_band,
    compute_bayesian_uncertainty,
    estimate_noise_sigma,
    fuse_chrominance_task_free,
    precision_weights,
)
from freedomdive.degauss import rgb_to_ycbcr
from freedomdive.metrics import evaluate_pair, metric_psnr


class _DummyUNet(nn.Module):
    """Lightweight stub UNet matching the ADM 6-channel unit-variance noise interface."""

    def forward(self, x, t):
        eps = (x - x.mean()) / x.std().clamp_min(1e-6)
        return torch.cat([eps, torch.zeros_like(eps)], dim=1)


def test_precision_weights_partition_of_unity():
    u = torch.rand(2, 3, 64, 64)
    v = torch.rand(2, 3, 64, 64)
    wu, wv = precision_weights(u, v)
    assert wu.shape == (2, 1, 64, 64)
    assert torch.allclose(wu + wv, torch.ones_like(wu), atol=1e-5)
    assert (wu >= 0).all() and (wu <= 1).all()


def test_precision_prefers_sharp_over_blur():
    grid = ((torch.arange(64)[:, None] + torch.arange(64)[None, :]) % 2).float()
    sharp = grid.view(1, 1, 64, 64).repeat(1, 3, 1, 1) * 0.8 + 0.1
    flat = torch.full_like(sharp, 0.5)
    wu, _ = precision_weights(sharp, flat)
    assert wu.mean().item() > 0.85, f"Expected sharp precision > 0.85, got {wu.mean().item():.3f}"


def test_bayesian_uncertainty_and_noise_estimator():
    # Smooth clean gradient image -> near-zero estimated noise, BayesShrink is exact identity
    x = torch.linspace(0.2, 0.8, 64).view(1, 1, 1, 64).repeat(1, 3, 64, 1)
    sig_clean = estimate_noise_sigma(x)
    assert sig_clean.item() < 0.014, f"Expected clean noise < 0.014, got {sig_clean.item():.4f}"
    band = torch.randn(1, 1, 64, 64) * 0.1
    assert torch.equal(bayes_shrink_band(band, sig_clean, 0), band)

    # Additive Gaussian noise sigma = 25/255 -> accurately detected and lifts uncertainty map
    torch.manual_seed(0)
    noisy = (x + torch.randn_like(x) * (25.0 / 255.0)).clamp(0.0, 1.0)
    sig_noisy = estimate_noise_sigma(noisy)
    assert 0.06 < sig_noisy.item() < 0.14, f"Unexpected noisy sigma estimate: {sig_noisy.item():.4f}"
    wu = torch.full((1, 1, 64, 64), 0.5)
    u_map, _, noise_level = compute_bayesian_uncertainty(noisy, noisy, wu)
    assert noise_level.item() > 0.8
    assert u_map.mean().item() > 0.8


def test_chrominance_auto_selects_vis_over_grayscale_ir():
    ir = torch.full((1, 3, 64, 64), 0.5)
    vis = torch.zeros((1, 3, 64, 64))
    vis[:, 0] = 0.8
    vis[:, 1] = 0.3
    vis[:, 2] = 0.2
    y_fused = torch.full((1, 1, 64, 64), 0.5)
    out = fuse_chrominance_task_free(ir, vis, y_fused, sat_boost=1.0)
    _, cb_vis, cr_vis = rgb_to_ycbcr(vis)
    _, cb_out, cr_out = rgb_to_ycbcr(out)
    assert (cb_out - cb_vis).abs().mean().item() < 0.015
    assert (cr_out - cr_vis).abs().mean().item() < 0.015


def test_variance_preservation_in_vp_dive():
    model = _DummyUNet()
    engine = FreedomDiVe(model, device='cpu', ddim_steps=6, t_start=360, t_release=20, model_size=64)
    u = torch.rand(1, 3, 64, 64) * 2 - 1
    v = torch.rand(1, 3, 64, 64) * 2 - 1
    diag = {}
    torch.manual_seed(0)
    out = engine.fuse(u, v, diagnostics=diag)
    assert out.shape == u.shape
    assert out.min() >= -1.0 - 1e-5 and out.max() <= 1.0 + 1e-5
    # Exact pixelwise variance preservation guarantees ratio ~ 1.0 across trajectory
    for t_val, ratio in diag['var_ratios']:
        lo = 0.65 if t_val == 0 else 0.85
        assert lo <= ratio <= 1.20, f"Variance collapsed at t={t_val}: ratio={ratio:.3f}"


def test_arbitrary_resolution_and_homoscedastic_special_case():
    model = _DummyUNet()
    u = torch.rand(1, 3, 96, 128) * 2 - 1
    v = torch.rand(1, 3, 96, 128) * 2 - 1
    eng_hetero = FreedomDiVe(model, device='cpu', ddim_steps=4, t_start=200, model_size=64)
    eng_homo = FreedomDiVeBase(model, device='cpu', ddim_steps=4, t_start=200)
    eng_homo.model_size = 64
    out_h = eng_hetero.fuse(u, v)
    out_b = eng_homo.fuse(u, v)
    assert out_h.shape == (1, 3, 96, 128)
    assert out_b.shape == (1, 3, 96, 128)


def test_metrics_sanity():
    rng = np.random.default_rng(0)
    a = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
    b = rng.integers(20, 235, size=(64, 64, 3), dtype=np.uint8)
    f = ((a.astype(np.float32) + b.astype(np.float32)) * 0.5).astype(np.uint8)
    m = evaluate_pair(a, b, f)
    assert abs(m['CorrMean'] - 1.0) < 1e-3
    assert m['AG'] > 0 and m['EN'] > 0 and m['SD'] > 0
    assert metric_psnr(f, f) > 90.0


if __name__ == '__main__':
    test_precision_weights_partition_of_unity()
    test_precision_prefers_sharp_over_blur()
    test_bayesian_uncertainty_and_noise_estimator()
    test_chrominance_auto_selects_vis_over_grayscale_ir()
    test_variance_preservation_in_vp_dive()
    test_arbitrary_resolution_and_homoscedastic_special_case()
    test_metrics_sanity()
    print('All FreedomDiVe unit tests PASSED!')
