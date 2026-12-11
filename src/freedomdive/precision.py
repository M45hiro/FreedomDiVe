"""Task-free heteroscedastic Gaussian precision estimation and multi-scale KL barycenter.

Generalizes Eq. (3)-(4) of FreedomDiVe from homoscedastic isotropic Gaussians
(Sigma_u = Sigma_v = sigma^2 I, which forces the KL barycenter to collapse to
the unweighted pixel mean (u+v)/2) to spatially varying heteroscedastic
precision Gaussians:

    p(u_t) = N(sqrt(abar_t) u, Lambda_u^{-1}),  p(v_t) = N(sqrt(abar_t) v, Lambda_v^{-1})

Minimizing KL(p(x_t) || p(u_t)) + KL(p(x_t) || p(v_t)) analytically yields the
precision-weighted Product-of-Experts (PoE) mean:

    mu* = W_u * (sqrt(abar_t) u) + W_v * (sqrt(abar_t) v),
    W_u = Lambda_u / (Lambda_u + Lambda_v),   W_v = Lambda_v / (Lambda_u + Lambda_v).

Key task-free mechanisms (identical across IVF, MFF, MEF, and Joint Fusion):
  - Noise-floor soft-thresholded multi-scale Fisher structural energy (rejects IR thermal
    dark-sky sensor noise while preserving real edges/focus/textures).
  - Edge-aware fast guided filtering of precision maps (snaps fusion transitions cleanly
    to true object boundaries, eliminating HDR halos and MFF focus ghosting).
  - Full-depth Laplacian/Gaussian pyramid KL barycenter (down to global 4x4 scale so
    extreme dynamic range transitions are seamlessly harmonized without luminance inversion).
"""
import torch
import torch.nn.functional as F


def gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 2D Gaussian blur with reflect padding (prevents border dark halos)."""
    if sigma <= 1e-4:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    ksize = 2 * radius + 1
    coords = torch.arange(ksize, device=x.device, dtype=x.dtype) - radius
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    c = x.shape[1]
    kx = g.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    ky = g.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    h, w = x.shape[-2:]
    mode_x = 'reflect' if radius < w else 'replicate'
    mode_y = 'reflect' if radius < h else 'replicate'
    x = F.pad(x, (radius, radius, 0, 0), mode=mode_x)
    x = F.conv2d(x, kx, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode=mode_y)
    x = F.conv2d(x, ky, groups=c)
    return x


def box_filter_2d(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Fast 2D box filter with reflect padding."""
    if radius <= 0:
        return x
    h, w = x.shape[-2:]
    r = min(radius, max(1, min(h, w) - 1))
    k = 2 * r + 1
    mode = 'reflect' if r < min(h, w) else 'replicate'
    xp = F.pad(x, (r, r, r, r), mode=mode)
    return F.avg_pool2d(xp, kernel_size=k, stride=1)


def guided_filter_gray(guide: torch.Tensor, src: torch.Tensor, radius: int = 8, eps: float = 1e-3) -> torch.Tensor:
    """Edge-preserving guided filter (He et al., TPAMI 2013) for [B, 1, H, W] tensors."""
    mean_I = box_filter_2d(guide, radius)
    mean_p = box_filter_2d(src, radius)
    corr_I = box_filter_2d(guide * guide, radius)
    corr_Ip = box_filter_2d(guide * src, radius)

    var_I = (corr_I - mean_I * mean_I).clamp_min(0.0)
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = box_filter_2d(a, radius)
    mean_b = box_filter_2d(b, radius)
    return (mean_a * guide + mean_b).clamp(0.0, 1.0)


def rgb_to_luma(img_01: torch.Tensor) -> torch.Tensor:
    """Rec.601/709 luminance Y in [0, 1] from RGB tensor [B, 3, H, W] in [0, 1]."""
    if img_01.shape[1] == 1:
        return img_01
    w = torch.tensor([0.299, 0.587, 0.114], device=img_01.device, dtype=img_01.dtype).view(1, 3, 1, 1)
    return (img_01 * w).sum(dim=1, keepdim=True)


def _structural_energy(y: torch.Tensor) -> torch.Tensor:
    """Noise-resistant multi-scale structural Fisher energy."""
    # Mild pre-denoise suppresses 1-pixel thermal/shot noise before gradient estimation
    ys = gaussian_blur_2d(y, 0.7)
    lap_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=y.device, dtype=y.dtype,
    ).view(1, 1, 3, 3)
    sx_k = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=y.device, dtype=y.dtype,
    ).view(1, 1, 3, 3) / 4.0
    sy_k = sx_k.transpose(-1, -2)

    yp = F.pad(ys, (1, 1, 1, 1), mode='reflect')
    lap = F.conv2d(yp, lap_k).abs()
    gx = F.conv2d(yp, sx_k)
    gy = F.conv2d(yp, sy_k)
    grad = torch.sqrt(gx * gx + gy * gy + 1e-8)

    # Also measure fine sharpness on raw y for ultra-fine focus edges (MFF)
    yp_raw = F.pad(y, (1, 1, 1, 1), mode='reflect')
    lap_raw = F.conv2d(yp_raw, lap_k).abs()

    # Noise-floor soft thresholding (~3.5/255): zeroes out flat dark-sky IR thermal grain
    raw_e = 0.45 * grad + 0.35 * lap + 0.20 * lap_raw
    return F.relu(raw_e - 0.014)


def compute_local_precision(
    img_01: torch.Tensor,
    sigma_smooth: float = 1.5,
    sal_weight: float = 0.55,
    flat_prior: float = 0.06,
    exposure_sigma: float = 0.26,
) -> torch.Tensor:
    """Compute task-free local information precision Lambda(I) for [B, C, H, W] in [0, 1].

    Combines three universal, modality-agnostic information cues:
      1. Noise-thresholded multi-scale structural Fisher energy (focus, crisp edges, texture).
      2. Multi-scale regional saliency |Y - G_sigma(Y)| (salient thermal targets & local contrast).
      3. Smooth dynamic-range fidelity:
         - In active/salient regions, a broad envelope preserves bright thermal targets (0.95)
           while still suppressing dead clipped highlights/crushed shadows.
         - In flat regions (struct ~ 0), a well-exposedness + chroma tie-breaker cleanly picks
           natural skies/lit interiors over blown white sheets or cold black thermal voids.
    """
    y = rgb_to_luma(img_01)

    # 1. Multi-scale structural energy (noise-floor thresholded)
    e_fine = _structural_energy(y)
    y_mid = gaussian_blur_2d(y, 1.8)
    e_mid = _structural_energy(y_mid)

    # Local contrast std (with noise-floor threshold)
    mu_loc = gaussian_blur_2d(y, 3.0)
    var_loc = (gaussian_blur_2d(y * y, 3.0) - mu_loc * mu_loc).clamp_min(0.0)
    std_loc = F.relu(torch.sqrt(var_loc + 1e-8) - 0.015)

    struct = e_fine + 0.75 * e_mid + 0.75 * std_loc

    # 2. Multi-scale regional saliency (bright thermal objects & prominent structures)
    sal_s = F.relu((y - gaussian_blur_2d(y, 6.0)).abs() - 0.015)
    sal_l = F.relu((y - gaussian_blur_2d(y, 18.0)).abs() - 0.020)
    saliency = 0.55 * sal_s + 0.45 * sal_l

    # 3. Dynamic-range reliability envelopes
    # Broad active envelope: barely attenuates bright thermal targets (Y=0.95 -> 0.68),
    # while penalizing extreme crushed blacks (Y=0.02 -> 0.45)
    rho_active = torch.exp(-((y - 0.56) ** 2) / (2.0 * 0.46 ** 2))
    # Well-exposedness for flat-region tie-breaking (rejects both 0.0 crushed & 1.0 blown flat sheets)
    rho_flat = torch.exp(-((y - 0.52) ** 2) / (2.0 * exposure_sigma ** 2))

    # Chromatic richness boost in flat regions (prefers natural blue/sunset sky over cold black IR sky)
    if img_01.shape[1] == 3:
        chroma = img_01.max(dim=1, keepdim=True).values - img_01.min(dim=1, keepdim=True).values
    else:
        chroma = torch.zeros_like(y)

    precision = (struct + sal_weight * saliency) * rho_active + flat_prior * rho_flat * (1.0 + 1.5 * chroma)

    if sigma_smooth > 0:
        precision = gaussian_blur_2d(precision, sigma_smooth)
    return precision.clamp_min(1e-6)


def precision_weights(
    u_01: torch.Tensor,
    v_01: torch.Tensor,
    sharpness_power: float = 2.2,
    sigma_smooth: float = 1.5,
    sal_weight: float = 0.55,
    flat_prior: float = 0.06,
    guided_radius: int = 8,
    guided_eps: float = 2e-3,
) -> tuple:
    """Edge-aware normalized heteroscedastic precision weights (W_u, W_v) summing to 1."""
    lu = compute_local_precision(u_01, sigma_smooth=sigma_smooth, sal_weight=sal_weight, flat_prior=flat_prior)
    lv = compute_local_precision(v_01, sigma_smooth=sigma_smooth, sal_weight=sal_weight, flat_prior=flat_prior)
    lu_p = lu.pow(sharpness_power)
    lv_p = lv.pow(sharpness_power)
    wu = lu_p / (lu_p + lv_p).clamp_min(1e-12)

    if guided_radius > 0:
        # Use joint edge-rich guide (max-contrast composite of both sources) to align weight
        # boundaries pixel-accurately to object edges (eliminates halos around balloons/caves/fences)
        yu, yv = rgb_to_luma(u_01), rgb_to_luma(v_01)
        guide = 0.5 * (yu + yv)
        wu = guided_filter_gray(guide, wu, radius=guided_radius, eps=guided_eps)

    wu = wu.clamp(0.0, 1.0)
    return wu, 1.0 - wu


def _downsample(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(gaussian_blur_2d(x, 1.0), scale_factor=0.5, mode='bilinear', align_corners=False)


def _upsample(x: torch.Tensor, size: tuple) -> torch.Tensor:
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def multiscale_kl_barycenter(
    u_01: torch.Tensor,
    v_01: torch.Tensor,
    sharpness_power: float = 2.4,
    base_power: float = 1.15,
) -> tuple:
    """Full-Depth Multi-Scale Laplacian Pyramid Heteroscedastic KL Barycenter.

    Decomposes images all the way down to global 4x4 scale (L = floor(log2(min(H,W))) - 1,
    e.g., 7 levels at 256x256) so extreme exposure/modality transitions never produce halos
    or tonal inversions:
      - Fine levels (k=0,1,2): edge-guided sharp precision weights (crisp focus, sharp IR targets,
        zero ghosting).
      - Coarse levels (k -> L-1): gentle smooth weights converging smoothly toward balanced
        global illumination (zero dark-sky inversion around bright backlit objects!).

    Returns:
        fused_01: multi-scale KL barycenter [B, C, H, W] in [0, 1].
        w_u_fine: finest-scale edge-guided precision weight for u [B, 1, H, W].
    """
    H, W = u_01.shape[-2:]
    # Full pyramid depth down to ~4x4 global scale (critical for halo-free MEF!)
    L = max(3, int(torch.tensor(min(H, W)).float().log2().floor().item()) - 1)

    r_fine = max(4, min(12, min(H, W) // 32))
    wu_fine, _ = precision_weights(
        u_01, v_01, sharpness_power=sharpness_power, sigma_smooth=1.2,
        guided_radius=r_fine, guided_eps=1.5e-3,
    )
    wu_base, _ = precision_weights(
        u_01, v_01, sharpness_power=base_power, sigma_smooth=3.5,
        flat_prior=0.10, guided_radius=r_fine * 2, guided_eps=1e-2,
    )

    # Build Gaussian pyramids
    g_u, g_v = [u_01], [v_01]
    g_wu_d, g_wu_b = [wu_fine], [wu_base]
    for _ in range(L - 1):
        g_u.append(_downsample(g_u[-1]))
        g_v.append(_downsample(g_v[-1]))
        g_wu_d.append(_downsample(g_wu_d[-1]))
        g_wu_b.append(_downsample(g_wu_b[-1]))

    # Build Laplacian pyramids
    lap_u, lap_v = [], []
    for k in range(L - 1):
        sz = g_u[k].shape[-2:]
        lap_u.append(g_u[k] - _upsample(g_u[k + 1], sz))
        lap_v.append(g_v[k] - _upsample(g_v[k + 1], sz))
    lap_u.append(g_u[-1])
    lap_v.append(g_v[-1])

    # Fuse each frequency band
    fused_lap = []
    for k in range(L - 1):
        # Smooth transition from sharp detail weights at k=0 to smooth illumination weights at coarse k
        alpha = (k / max(L - 1, 1)) ** 0.85
        wk = (1.0 - alpha) * g_wu_d[k] + alpha * g_wu_b[k]
        fused_lap.append(wk * lap_u[k] + (1.0 - wk) * lap_v[k])

    # Coarsest global DC level: gently pull extreme weights slightly toward 0.5 to prevent
    # global tonal inversion (e.g., turning sunlit sky black in extreme MEF!)
    wb = 0.75 * g_wu_b[-1] + 0.25 * 0.5
    fused_lap.append(wb * lap_u[-1] + (1.0 - wb) * lap_v[-1])

    # Reconstruct coarse-to-fine
    out = fused_lap[-1]
    for k in range(L - 2, -1, -1):
        out = _upsample(out, fused_lap[k].shape[-2:]) + fused_lap[k]

    return out.clamp(0.0, 1.0), wu_fine


def estimate_noise_sigma(img_01: torch.Tensor) -> torch.Tensor:
    """Robust universal Donoho-Johnstone MAD noise-floor estimator on diagonal Haar wavelet (HH1).

    Returns per-image noise standard deviation tensor of shape [B, 1, 1, 1] in [0, 1] intensity scale.
    """
    y = rgb_to_luma(img_01)
    k = torch.tensor(
        [[[[0.5, -0.5], [-0.5, 0.5]]]], device=y.device, dtype=y.dtype,
    )
    hh = F.conv2d(y, k)
    med = hh.abs().flatten(1).median(dim=1).values
    return (med / 0.6745).view(-1, 1, 1, 1)


def compute_bayesian_uncertainty(
    u_01: torch.Tensor,
    v_01: torch.Tensor,
    wu: torch.Tensor,
) -> tuple:
    """Compute the task-free Heteroscedastic Bayesian Uncertainty Map U(x) in [0, 1].

    Directly derived from the heteroscedastic Gaussian fusion model:
      1. Inter-source KL conflict variance: 4 * wu * (1 - wu) * (Yu - Yv)^2
         (peaks where both sources have comparable precision yet strongly disagree:
          focus transitions, exposure seams, and opposite-polarity IR-VIS boundaries).
      2. Epistemic joint-clipping / under-overexposure uncertainty:
         1 - max(rho_well(Yu), rho_well(Yv)) (peaks where neither source is well-exposed).
      3. Universal MAD sensor noise floor sigma_n (near zero on clean benchmarks, rises smoothly
         under thermal fixed-pattern or low-light sensor noise).

    Returns:
        (U, sig_n, noise_level) where U has shape [B, 1, H, W] in [0, 1],
        sig_n has shape [B, 1, 1, 1], and noise_level has shape [B, 1, 1, 1] in [0, 1].
    """
    yu = rgb_to_luma(u_01)
    yv = rgb_to_luma(v_01)

    conflict = 4.0 * wu * (1.0 - wu) * (yu - yv).pow(2)
    conflict_n = (conflict / 0.035).clamp(0.0, 1.0)

    well_u = torch.exp(-0.5 * ((yu - 0.5) / 0.24).pow(2))
    well_v = torch.exp(-0.5 * ((yv - 0.5) / 0.24).pow(2))
    joint_bad = (1.0 - torch.maximum(well_u, well_v)).clamp(0.0, 1.0)

    sig_n = torch.maximum(estimate_noise_sigma(u_01), estimate_noise_sigma(v_01))
    noise_level = ((sig_n - 0.015) / 0.045).clamp(0.0, 1.0)

    u_struct = (0.60 * conflict_n + 0.35 * joint_bad).clamp(0.0, 1.0)
    u_map = torch.maximum(u_struct, noise_level).clamp(0.0, 1.0)
    u_map = gaussian_blur_2d(u_map, 2.0)
    return u_map, sig_n, noise_level
