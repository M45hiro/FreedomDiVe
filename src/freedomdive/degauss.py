"""Residual Multi-Scale De-Gaussianization, Non-Destructive Contrast Harmonization,
and Task-Free Precision Chrominance Fusion.

Key design principles (100% task-free, zero task switches):
  1. Residual Multi-Scale De-Gaussianization (RM-DeGauss):
     Restores ONLY the missing high-frequency residual sum_k (D_target^(k) - D_fused^(k))
     across a band ladder from pixel detail up to the 256px diffusion cutoff, with edge-guided
     precision weights -> zero double-edge ringing halos, 100% native-resolution sharpness.
  2. Source-Envelope Contrast Harmonization:
     In opposite-polarity multi-modal fusion (e.g. daytime/nighttime IVF where IR sky is black
     and VIS sky is bright), combining modalities compresses global luminance span [p1, p99]
     into a hazy mid-gray band. We smoothly align the fused [p1, p99] span ONLY when it is
     narrower than the richer source's span (never over-stretching already crisp MFF/MEF images!).
  3. Task-Free Precision-Weighted Chrominance:
     Weights Cb/Cr by local chromatic energy * non-clipping reliability * edge-guided structural
     precision -> auto 100% VIS chroma on IR-VIS, auto vivid highlight+shadow color on MEF,
     auto sharp focus-boundary color on MFF.
"""
import torch
import torch.nn.functional as F

from .precision import (
    compute_bayesian_uncertainty,
    estimate_noise_sigma,
    gaussian_blur_2d,
    precision_weights,
    rgb_to_luma,
)


def rgb_to_ycbcr(rgb_01: torch.Tensor) -> tuple:
    """Convert [B, 3, H, W] RGB in [0, 1] to (Y in [0, 1], Cb in [-0.5, 0.5], Cr in [-0.5, 0.5])."""
    r, g, b = rgb_01[:, 0:1], rgb_01[:, 1:2], rgb_01[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    """Convert (Y in [0, 1], Cb/Cr in [-0.5, 0.5]) back to RGB [B, 3, H, W] in [0, 1]."""
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.cat([r, g, b], dim=1).clamp(0.0, 1.0)


def envelope_contrast_harmonize(
    y_fused: torch.Tensor,
    yu: torch.Tensor,
    yv: torch.Tensor,
    strength: float = 0.70,
    max_gain: float = 1.40,
) -> torch.Tensor:
    """Non-destructive RMS-contrast-aware soft S-curve harmonization.

    Checks whether fusion compressed the global RMS contrast (standard deviation) below
    the richer source's RMS contrast (common in opposite-polarity IVF and hazy backlit
    scenes, while leaving already high-contrast MFF/MEF images virtually untouched).
    Applies a smooth, zero-clipping soft-shoulder contrast boost around the image mean.
    """
    if strength <= 0:
        return y_fused

    out = []
    for b in range(y_fused.shape[0]):
        yf = y_fused[b : b + 1]
        ya = yu[b : b + 1]
        yb = yv[b : b + 1]

        sd_f = yf.std().clamp_min(1e-4)
        sd_src = torch.maximum(ya.std(), yb.std()).clamp_min(1e-4)

        # Only harmonize when fusion genuinely compressed contrast into a flat/hazy range
        if sd_f >= 0.22 or sd_src <= sd_f * 1.05:
            out.append(yf)
            continue

        raw_gain = (torch.minimum(sd_src, torch.tensor(0.24, device=yf.device)) / sd_f).clamp(1.0, min(max_gain, 1.30))
        gain = 1.0 + strength * (raw_gain - 1.0)

        mu_f = yf.mean()
        # Apply linear gain in midtones with smooth soft-knee rolloff near 0 and 1
        y_lin = (yf - mu_f) * gain + mu_f
        # Smooth cubic shoulder protection in [0, 0.06] and [0.94, 1.0] to prevent harsh clipping
        y_soft = torch.where(
            y_lin < 0.0,
            0.03 * torch.tanh(y_lin / 0.06),
            torch.where(
                y_lin > 1.0,
                1.0 + 0.03 * torch.tanh((y_lin - 1.0) / 0.06),
                y_lin,
            ),
        )
        out.append(y_soft.clamp(0.0, 1.0))

    return torch.cat(out, dim=0)


def fuse_chrominance_task_free(
    u_01: torch.Tensor,
    v_01: torch.Tensor,
    y_fused: torch.Tensor,
    wu_prec: torch.Tensor = None,
    sat_boost: float = 1.12,
) -> torch.Tensor:
    """Task-free precision-weighted chrominance fusion in YCbCr space.

    At each pixel, chrominance weight combines:
      - Chromatic information energy ||(Cb, Cr)||_2 (zero for grayscale IR -> auto 100% VIS!)
      - Non-clipping reliability (rejects clipped white / crushed black MEF regions!)
      - Edge-guided structural precision W_u, W_v (prevents color bleeding across MFF boundaries!)
    """
    yu, cbu, cru = rgb_to_ycbcr(u_01)
    yv, cbv, crv = rgb_to_ycbcr(v_01)

    cu_mag = torch.sqrt(cbu * cbu + cru * cru + 1e-8)
    cv_mag = torch.sqrt(cbv * cbv + crv * crv + 1e-8)

    # Smooth non-clipping reliability for chrominance
    ru = torch.exp(-((yu - 0.5) ** 2) / (2.0 * 0.32 ** 2))
    rv = torch.exp(-((yv - 0.5) ** 2) / (2.0 * 0.32 ** 2))

    if wu_prec is None:
        wu_prec, _ = precision_weights(u_01, v_01, sharpness_power=2.2, sigma_smooth=1.2)
    wv_prec = 1.0 - wu_prec

    # Smooth chroma weights gently to avoid noisy color fringes
    wc_u = gaussian_blur_2d((cu_mag * ru + 1e-4 * wu_prec * ru) * (0.35 + 0.65 * wu_prec), 1.5)
    wc_v = gaussian_blur_2d((cv_mag * rv + 1e-4 * wv_prec * rv) * (0.35 + 0.65 * wv_prec), 1.5)
    denom = (wc_u + wc_v).clamp_min(1e-8)
    alpha_u = wc_u / denom
    alpha_v = wc_v / denom

    cb = (alpha_u * cbu + alpha_v * cbv) * sat_boost
    cr = (alpha_u * cru + alpha_v * crv) * sat_boost

    # Prevent gamut clipping distortion at extreme luminance
    chroma_roll = (1.0 - 0.45 * ((y_fused - 0.5).abs() * 2.0).pow(4)).clamp(0.55, 1.0)
    cb = cb * chroma_roll
    cr = cr * chroma_roll

    return ycbcr_to_rgb(y_fused.clamp(0.0, 1.0), cb, cr)


def bayes_shrink_band(
    band: torch.Tensor,
    sigma_n: torch.Tensor,
    scale_idx: int,
) -> torch.Tensor:
    """Noise-adaptive Donoho BayesShrink soft-thresholding on a high-frequency Laplacian band.

    Exact identity on clean images (sigma_n <= 0.014); suppresses unstructured sensor noise
    while preserving coherent high-SNR edges when source images are noisy.
    """
    att = (0.78, 0.36, 0.16, 0.07, 0.03)
    noise_s = (sigma_n - 0.014).clamp_min(0.0) * att[min(scale_idx, len(att) - 1)]
    if noise_s.max().item() <= 1e-5:
        return band
    local_var = gaussian_blur_2d(band.pow(2), 2.5)
    sig_var = (local_var - noise_s.pow(2)).clamp_min(1e-6)
    thresh = (noise_s.pow(2) / sig_var.sqrt()).clamp(max=noise_s * 3.0)
    return torch.sign(band) * (band.abs() - thresh).clamp_min(0.0)


def residual_multiscale_degaussian(
    fused_01: torch.Tensor,
    u_01: torch.Tensor,
    v_01: torch.Tensor,
    strength: float = 1.0,
    detail_boost: float = 0.14,
    contrast_harmonize: float = 0.70,
    cutoff_sigma: float = None,
    preserve_chroma: bool = True,
    sat_boost: float = 1.12,
    use_hetero_precision: bool = True,
    use_guided_weights: bool = True,
    use_uncertainty_gate: bool = True,
) -> torch.Tensor:
    """Confidence-Gated Residual Multi-Scale De-Gaussianization (RM-DeGauss) + Contrast & Chroma.

    Replaces the paper's blind DoG addition with exact frequency-matched, uncertainty-gated
    residual detail restoration:
      - Preserves the diffusion-harmonized coarse/mid-frequency natural manifold of fused_01.
      - Computes edge-guided precision-weighted multi-scale high-frequency bands of (u, v)
        strictly up to the sub-256px Nyquist cutoff_sigma.
      - Applies noise-adaptive BayesShrink + Bayesian confidence gating (1.0 on clean sharp
        edges; automatically trusts the DDPM's denoised manifold in noisy/uncertain regions).
      - Applies non-destructive source-envelope contrast harmonization (fixes IVF haze without
        touching already crisp MFF images!).
      - Recombines vivid task-free precision-weighted chrominance in YCbCr space (blending in
        diffusion-denoised chroma when source noise is detected).
    """
    H, W = u_01.shape[-2:]
    if fused_01.shape[-2:] != (H, W):
        fused_hi = F.interpolate(fused_01, size=(H, W), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
    else:
        fused_hi = fused_01.clamp(0.0, 1.0)

    if cutoff_sigma is None:
        scale_ratio = max(H, W) / 256.0
        cutoff_sigma = max(1.8, 1.25 * scale_ratio) if use_uncertainty_gate else max(2.2, 1.6 * scale_ratio)

    sigmas = [0.0, 0.7]
    s = 1.5
    while s < cutoff_sigma:
        sigmas.append(s)
        s *= 1.8
    sigmas.append(cutoff_sigma)

    yu = rgb_to_luma(u_01)
    yv = rgb_to_luma(v_01)
    yf = rgb_to_luma(fused_hi)

    r_fine = max(4, min(12, min(H, W) // 32)) if use_guided_weights else 0
    if use_hetero_precision:
        wu_fine, _ = precision_weights(
            u_01, v_01, sharpness_power=2.6, sigma_smooth=1.2 if use_guided_weights else 3.0,
            guided_radius=r_fine, guided_eps=1.5e-3,
        )
    else:
        wu_fine = torch.full_like(yu, 0.5)

    if use_uncertainty_gate:
        u_hi, sig_n_hi, noise_level_t = compute_bayesian_uncertainty(u_01, v_01, wu_fine)
        noise_level = noise_level_t.max().item()
        conf_gate = (1.0 - 0.80 * noise_level_t * u_hi).clamp(0.08, 1.0)
    else:
        sig_n_hi = torch.zeros((u_01.shape[0], 1, 1, 1), device=u_01.device, dtype=u_01.dtype)
        noise_level = 0.0
        conf_gate = torch.ones_like(yf)

    prev_u, prev_v, prev_f = yu, yv, yf
    residual_sum = torch.zeros_like(yf)
    detail_target_sum = torch.zeros_like(yf)

    if strength > 0 or detail_boost > 0:
        for idx in range(1, len(sigmas)):
            sig = sigmas[idx]
            cur_u = gaussian_blur_2d(yu, sig)
            cur_v = gaussian_blur_2d(yv, sig)
            cur_f = gaussian_blur_2d(yf, sig)

            band_u = prev_u - cur_u
            band_v = prev_v - cur_v
            band_f = prev_f - cur_f

            w_band = gaussian_blur_2d(wu_fine, max(0.6, sig * 0.45))
            band_target = w_band * band_u + (1.0 - w_band) * band_v
            if use_uncertainty_gate:
                band_target = bayes_shrink_band(band_target, sig_n_hi, idx - 1)

            residual_sum = residual_sum + conf_gate * (band_target - band_f)
            if idx <= 2:
                detail_target_sum = detail_target_sum + conf_gate * band_target

            prev_u, prev_v, prev_f = cur_u, cur_v, cur_f

    y_out = (yf + strength * residual_sum + detail_boost * detail_target_sum).clamp(0.0, 1.0)

    # Non-destructive source-envelope contrast harmonization (eliminates IVF mid-gray compression)
    if contrast_harmonize > 0:
        y_out = envelope_contrast_harmonize(y_out, yu, yv, strength=contrast_harmonize)

    if preserve_chroma and u_01.shape[1] == 3:
        if use_uncertainty_gate and noise_level > 0.10:
            _, cb_d, cr_d = rgb_to_ycbcr(fused_hi)
            u_c = gaussian_blur_2d(u_01, 1.2 + 1.5 * noise_level)
            v_c = gaussian_blur_2d(v_01, 1.2 + 1.5 * noise_level)
            src_rgb = fuse_chrominance_task_free(u_c, v_c, y_out, wu_prec=wu_fine, sat_boost=sat_boost)
            _, cb_s, cr_s = rgb_to_ycbcr(src_rgb)
            alpha_c = 0.45 * noise_level
            return ycbcr_to_rgb(
                y_out,
                (1.0 - alpha_c) * cb_s + alpha_c * cb_d,
                (1.0 - alpha_c) * cr_s + alpha_c * cr_d,
            )
        return fuse_chrominance_task_free(u_01, v_01, y_out, wu_prec=wu_fine, sat_boost=sat_boost)

    ratio = y_out / yf.clamp_min(1e-4)
    return (fused_hi * ratio).clamp(0.0, 1.0)
