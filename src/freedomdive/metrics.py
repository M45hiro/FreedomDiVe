"""Standard quantitative evaluation metrics for task-agnostic image fusion.

Implements:
  - SCD  : Sum of Correlation Difference (Aslantas & Bendes, 2015)
  - AG   : Average Gradient
  - EN   : Shannon Information Entropy
  - SD   : Standard Deviation (global contrast)
  - SF   : Spatial Frequency
  - Qabf : Gradient-based edge preservation (Xydeas & Petrovic, 2000)
  - MI   : Mutual Information (MI(A,F) + MI(B,F))
  - VIFF : Multi-scale Visual Information Fidelity for Fusion (Han et al., 2013)
  - CF   : Hasler-Susstrunk Colorfulness
  - CorrMean : Pearson correlation with trivial pixel mean (A+B)/2 (mean-collapse diagnostic)
"""
import numpy as np
from scipy.ndimage import gaussian_filter, sobel


def _to_gray_255(img: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB or gray image to float64 grayscale in [0, 255]."""
    arr = np.asarray(img, dtype=np.float64)
    if arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    if arr.ndim == 3:
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    return arr


def _to_rgb_255(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    if arr.max() <= 1.0 + 1e-6:
        arr = arr * 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return arr


def _corr2(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def metric_scd(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
    """Sum of Correlation Difference: corr(F - B, A) + corr(F - A, B)."""
    ga, gb, gf = _to_gray_255(a), _to_gray_255(b), _to_gray_255(f)
    return _corr2(gf - gb, ga) + _corr2(gf - ga, gb)


def metric_ag(f: np.ndarray) -> float:
    """Average Gradient (standard MATLAB forward-difference definition)."""
    gf = _to_gray_255(f)
    dx = np.diff(gf, axis=1)[:-1, :]
    dy = np.diff(gf, axis=0)[:, :-1]
    return float(np.mean(np.sqrt((dx ** 2 + dy ** 2) / 2.0)))


def metric_psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio (dB) between two RGB/grayscale images in [0, 255]."""
    arr_a = _to_rgb_255(a)
    arr_b = _to_rgb_255(b)
    mse = float(np.mean((arr_a - arr_b) ** 2))
    return float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-10)))


def metric_en(f: np.ndarray) -> float:
    """Shannon Information Entropy (bits)."""
    gf = np.clip(np.round(_to_gray_255(f)), 0, 255).astype(np.int64)
    hist = np.bincount(gf.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def metric_sd(f: np.ndarray) -> float:
    """Standard Deviation (global contrast)."""
    gf = _to_gray_255(f)
    return float(np.std(gf))


def metric_sf(f: np.ndarray) -> float:
    """Spatial Frequency."""
    gf = _to_gray_255(f)
    rf = np.sqrt(np.mean(np.diff(gf, axis=1) ** 2))
    cf = np.sqrt(np.mean(np.diff(gf, axis=0) ** 2))
    return float(np.sqrt(rf ** 2 + cf ** 2))


def metric_qabf(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
    """Xydeas & Petrovic (2000) gradient-based fusion performance Q^{AB/F}."""
    ga, gb, gf = _to_gray_255(a), _to_gray_255(b), _to_gray_255(f)

    def grad(img):
        gx = sobel(img, axis=1, mode='reflect') / 4.0
        gy = sobel(img, axis=0, mode='reflect') / 4.0
        mag = np.sqrt(gx ** 2 + gy ** 2)
        ang = np.arctan2(gy, gx)
        return mag, ang

    gA, aA = grad(ga)
    gB, aB = grad(gb)
    gF, aF = grad(gf)

    Tg, kg, Dg = 0.9994, -15.0, 0.5
    Ta, ka, Da = 0.9879, -22.0, 0.8

    def q_single(gS, aS):
        G = np.where(gS > gF, gF / np.maximum(gS, 1e-12), gS / np.maximum(gF, 1e-12))
        G = np.where((gS < 1e-12) & (gF < 1e-12), 1.0, G)
        A = 1.0 - np.abs(aS - aF) / (np.pi / 2.0)
        # Wrap angular difference into [0, pi/2]
        diff = np.abs(aS - aF)
        diff = np.minimum(diff, 2 * np.pi - diff)
        diff = np.minimum(diff, np.pi - diff)
        A = 1.0 - diff / (np.pi / 2.0)
        Qg = Tg / (1.0 + np.exp(kg * (G - Dg)))
        Qa = Ta / (1.0 + np.exp(ka * (A - Da)))
        return Qg * Qa

    QAF = q_single(gA, aA)
    QBF = q_single(gB, aB)
    denom = np.sum(gA + gB)
    if denom < 1e-12:
        return 0.0
    return float(np.sum(QAF * gA + QBF * gB) / denom)


def _mutual_info(x: np.ndarray, y: np.ndarray) -> float:
    xb = np.clip(np.round(x), 0, 255).astype(np.int64)
    yb = np.clip(np.round(y), 0, 255).astype(np.int64)
    joint, _, _ = np.histogram2d(xb.ravel(), yb.ravel(), bins=256, range=[[0, 256], [0, 256]])
    pxy = joint / np.maximum(joint.sum(), 1e-12)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    hx = -np.sum(px[px > 0] * np.log2(px[px > 0]))
    hy = -np.sum(py[py > 0] * np.log2(py[py > 0]))
    hxy = -np.sum(pxy[nz] * np.log2(pxy[nz]))
    return float(hx + hy - hxy)


def metric_mi(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
    """Mutual Information: MI(A, F) + MI(B, F)."""
    ga, gb, gf = _to_gray_255(a), _to_gray_255(b), _to_gray_255(f)
    return _mutual_info(ga, gf) + _mutual_info(gb, gf)


def _vif_single_scale(ref: np.ndarray, dist: np.ndarray, sigma_n_sq: float = 2.0, sigma: float = 1.5):
    mu1 = gaussian_filter(ref, sigma)
    mu2 = gaussian_filter(dist, sigma)
    s1_sq = np.maximum(gaussian_filter(ref * ref, sigma) - mu1 * mu1, 0.0)
    s2_sq = np.maximum(gaussian_filter(dist * dist, sigma) - mu2 * mu2, 0.0)
    s12 = gaussian_filter(ref * dist, sigma) - mu1 * mu2

    eps = 1e-10
    g = np.where(s1_sq > eps, s12 / np.maximum(s1_sq, eps), 0.0)
    sv_sq = np.maximum(s2_sq - g * s12, 0.0)
    g = np.where(g < 0, 0.0, g)
    sv_sq = np.where(g <= 0, s2_sq, sv_sq)

    num = np.sum(np.log10(1.0 + (g ** 2) * s1_sq / (sv_sq + sigma_n_sq)))
    den = np.sum(np.log10(1.0 + s1_sq / sigma_n_sq))
    return num, den


def metric_viff(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
    """Visual Information Fidelity for Fusion (multi-scale, Han et al. 2013)."""
    ga, gb, gf = _to_gray_255(a), _to_gray_255(b), _to_gray_255(f)
    num_tot, den_tot = 0.0, 0.0
    for scale in range(4):
        if scale > 0:
            ga = gaussian_filter(ga, 1.0)[::2, ::2]
            gb = gaussian_filter(gb, 1.0)[::2, ::2]
            gf = gaussian_filter(gf, 1.0)[::2, ::2]
        if min(ga.shape) < 8:
            break
        na, da = _vif_single_scale(ga, gf)
        nb, db = _vif_single_scale(gb, gf)
        num_tot += na + nb
        den_tot += da + db
    return float(num_tot / max(den_tot, 1e-12))


def metric_colorfulness(f: np.ndarray) -> float:
    """Hasler & Susstrunk (2003) colorfulness metric."""
    rgb = _to_rgb_255(f)
    rg = rgb[..., 0] - rgb[..., 1]
    yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    std_rgyb = np.sqrt(np.var(rg) + np.var(yb))
    mean_rgyb = np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    return float(std_rgyb + 0.3 * mean_rgyb)


def metric_corr_mean(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> float:
    """Pearson correlation between fused image and trivial average (A+B)/2."""
    ga, gb, gf = _to_gray_255(a), _to_gray_255(b), _to_gray_255(f)
    return _corr2(gf, 0.5 * (ga + gb))


def evaluate_pair(a: np.ndarray, b: np.ndarray, f: np.ndarray) -> dict:
    """Compute all standard fusion metrics for one (A, B, F) triplet."""
    return {
        'SCD': metric_scd(a, b, f),
        'AG': metric_ag(f),
        'EN': metric_en(f),
        'SD': metric_sd(f),
        'SF': metric_sf(f),
        'Qabf': metric_qabf(a, b, f),
        'MI': metric_mi(a, b, f),
        'VIFF': metric_viff(a, b, f),
        'CF': metric_colorfulness(f),
        'CorrMean': metric_corr_mean(a, b, f),
    }


def summarize_metrics(rows: list) -> dict:
    keys = [k for k in rows[0].keys() if k != 'name']
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
