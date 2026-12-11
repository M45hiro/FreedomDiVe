"""Benchmark dataset discovery & synthetic joint-fusion dataset utilities."""
import glob
import os
import re
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def collect_benchmark_pairs(data_root: str, dataset: str) -> list:
    """Return sorted list of (name, path_a, path_b) tuples for a benchmark dataset."""
    pairs = []
    if dataset == 'lytro_color':
        folder = os.path.join(data_root, 'lytro_color')
        for a in sorted(glob.glob(os.path.join(folder, 'lytro-*-A.jpg'))):
            base = os.path.basename(a)[:-len('-A.jpg')]
            b = os.path.join(folder, base + '-B.jpg')
            if os.path.exists(b):
                pairs.append((base, a, b))
    elif dataset == 'lytro':
        folder = os.path.join(data_root, 'lytro', 'MF_Dataset')
        if os.path.isdir(folder):
            sets = {}
            for f in os.listdir(folder):
                m = re.match(r'(.+?)([1-4])\.(png|bmp|jpg|tif)$', f)
                if m:
                    sets.setdefault(m.group(1), {})[m.group(2)] = f
            for base in sorted(s for s, v in sets.items() if all(k in v for k in '1234')):
                pairs.append((base, os.path.join(folder, sets[base]['1']), os.path.join(folder, sets[base]['4'])))
    elif dataset == 'mefb':
        folder = os.path.join(data_root, 'mefb')
        for a in sorted(glob.glob(os.path.join(folder, '*_A.*'))):
            ext = os.path.splitext(a)[1]
            base = os.path.basename(a)[:-len('_A' + ext)]
            b = os.path.join(folder, base + '_B' + ext)
            if os.path.exists(b):
                pairs.append((base, a, b))
    elif dataset == 'roadscene':
        folder = os.path.join(data_root, 'roadscene')
        for a in sorted(glob.glob(os.path.join(folder, '*_IR.jpg'))):
            base = os.path.basename(a)[:-len('_IR.jpg')]
            b = os.path.join(folder, base + '_VIS.jpg')
            if os.path.exists(b):
                pairs.append((base, a, b))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return pairs


def load_pair_rgb(pa: str, pb: str, max_side: int = None) -> tuple:
    """Load pair (A, B) aligned to B's aspect ratio, optionally capped at max_side."""
    ib = Image.open(pb).convert('RGB')
    W, H = ib.size
    if max_side is not None and max(W, H) > max_side:
        scale = max_side / max(W, H)
        W, H = int(round(W * scale)), int(round(H * scale))
        ib = ib.resize((W, H), Image.LANCZOS)
    ia = Image.open(pa).convert('RGB').resize((W, H), Image.LANCZOS)
    return np.asarray(ia, dtype=np.uint8), np.asarray(ib, dtype=np.uint8)


def apply_synthetic_defocus_pair(a_u8: np.ndarray, b_u8: np.ndarray, sigma: float = 4.0) -> tuple:
    """Create a deterministic Joint-Fusion pair (complementary spatial defocus on A and B).

    A is sharp on the left half & defocused on the right; B is defocused on the left & sharp
    on the right (smooth cosine transition), simulating compound MFF+MEF or MFF+IVF scenarios.
    """
    H, W = a_u8.shape[:2]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :, None]
    mask = 0.5 * (1.0 - np.tanh((x - 0.5) / 0.08))  # 1 on left, 0 on right

    a_f = a_u8.astype(np.float32)
    b_f = b_u8.astype(np.float32)
    a_blur = np.stack([gaussian_filter(a_f[..., c], sigma) for c in range(3)], axis=-1)
    b_blur = np.stack([gaussian_filter(b_f[..., c], sigma) for c in range(3)], axis=-1)

    a_out = (mask * a_f + (1.0 - mask) * a_blur).clip(0, 255).astype(np.uint8)
    b_out = ((1.0 - mask) * b_f + mask * b_blur).clip(0, 255).astype(np.uint8)
    return a_out, b_out
