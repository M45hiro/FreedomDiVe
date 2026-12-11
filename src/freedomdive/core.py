"""FreedomDiVe Core Diffusion Fusion Engines.

Implements the unified heteroscedastic Gaussian-latent diffusion fusion framework described in
docs/FreedomDiVe_Methodology_v3.pdf:
  1. FreedomDiVePlus (alias: FreedomDiVe): General heteroscedastic Bayesian formulation:
       - Stage 1: Heteroscedastic Multi-Scale Precision KL Barycenter & Bayesian Uncertainty Map
       - Stage 2: Uncertainty-Guided Pixelwise Variance-Preserving Coupled-Noise NCL & DDIM Sampling
       - Stage 3: Confidence-Gated BayesShrink Residual Multi-Scale De-Gaussianization,
                  Non-Destructive RMS Contrast Harmonization, and Precision YCbCr Chrominance
  2. FreedomDiVeBase: Homoscedastic special case (Proposition A.1: uniform precisions, constant
     1/3 prior weight, averaged DoG De-Gaussianization) with exact variance-preserving sampling.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .precision import (
    compute_bayesian_uncertainty,
    estimate_noise_sigma,
    gaussian_blur_2d,
    multiscale_kl_barycenter,
    precision_weights,
)
from .degauss import residual_multiscale_degaussian, fuse_chrominance_task_free, rgb_to_ycbcr


def linear_beta_schedule(T: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02) -> np.ndarray:
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


class FreedomDiVePlus:
    """Enhanced task-free, training-free diffusion image fusion (FreedomDiVe++)."""

    def __init__(
        self,
        model,
        betas=None,
        device: str = 'cuda',
        T: int = 1000,
        ddim_steps: int = 20,
        t_start: int = 360,
        t_release: int = 20,
        lambda_ncl: float = 0.45,
        prior_weight: float = 0.25,
        omega_min: float = 0.06,
        omega_max: float = 0.60,
        stochastic_gamma: float = 0.20,
        clip_denoised: bool = True,
        model_size: int = 256,
        degauss_strength: float = 1.0,
        detail_boost: float = 0.14,
        contrast_harmonize: float = 0.70,
        sat_boost: float = 1.12,
        use_luma_diffusion: bool = True,
        use_hetero_precision: bool = True,
        use_guided_pyramid: bool = True,
        use_vp_coupling: bool = True,
        use_uncertainty_guidance: bool = True,
        preserve_chroma: bool = True,
        verbose: bool = False,
    ):
        """
        Args:
            model: Frozen pretrained unconditional ADM DDPM UNet (256x256).
            betas: Linear noise schedule array of length T (default standard DDPM).
            device: Torch device.
            T: Total training diffusion timesteps (1000).
            ddim_steps: Number of effective DDIM reverse steps (default 20: fast & high-fidelity).
            t_start: Starting timestep in Gaussian latent space (default 300).
            t_release: Low-noise release timestep below which NCL anchoring smoothly relaxes so
                       the frozen DDPM lands cleanly on the natural-image manifold (default 60).
            lambda_ncl: Momentum coefficient lambda in Eq. (8) during anchored phase.
            prior_weight: Weight of unconditional DDPM prior score during anchored phase.
            stochastic_gamma: Controlled VP-Dislocated stochasticity at high t (anneals to 0).
            clip_denoised: Clamp predicted x_0 to [-1, 1] per paper Table 1.
            model_size: Operating resolution of the pretrained UNet (256).
            degauss_strength: Strength of Residual Multi-Scale De-Gaussianization (0 disables).
            detail_boost: Gentle micro-contrast crispness boost in fine bands.
            contrast_harmonize: Non-destructive RMS contrast harmonization strength.
            sat_boost: Mild chrominance saturation factor for vivid visual perception.
            use_luma_diffusion: Harmonize chrominance before RGB UNet so IR-VIS never desaturates.
            verbose: Show tqdm progress bar.
        """
        self.model = model
        self.device = torch.device(device)
        self.T = T
        self.ddim_steps = ddim_steps
        self.t_start = min(t_start, T - 1)
        self.t_release = min(t_release, self.t_start)
        self.lamb = lambda_ncl
        self.prior_weight = prior_weight
        self.omega_min = omega_min
        self.omega_max = omega_max
        self.stochastic_gamma = stochastic_gamma
        self.clip_denoised = clip_denoised
        self.model_size = model_size
        self.degauss_strength = degauss_strength
        self.detail_boost = detail_boost
        self.contrast_harmonize = contrast_harmonize
        self.sat_boost = sat_boost
        self.use_luma_diffusion = use_luma_diffusion
        self.use_hetero_precision = use_hetero_precision
        self.use_guided_pyramid = use_guided_pyramid
        self.use_vp_coupling = use_vp_coupling
        self.use_uncertainty_guidance = use_uncertainty_guidance
        self.preserve_chroma = preserve_chroma
        self.verbose = verbose

        if betas is None:
            betas = linear_beta_schedule(T)
        betas_t = torch.tensor(betas, dtype=torch.float32, device=self.device)
        alphas = 1.0 - betas_t
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def _gather(self, arr: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return arr[t].view(-1, 1, 1, 1)

    def _predict_eps(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        out = self.model(x_t, t)
        if out.shape[1] > x_t.shape[1]:
            out = out[:, : x_t.shape[1]]
        return out

    def _build_timesteps(self, t_start_eff: int = None) -> list:
        """Build strictly decreasing DDIM timestep schedule ending cleanly at t=0 -> clean."""
        t0 = self.t_start if t_start_eff is None else min(int(t_start_eff), self.T - 1)
        ts = np.linspace(t0, 0, self.ddim_steps, dtype=np.int64).tolist()
        dedup = []
        for val in ts:
            if not dedup or val != dedup[-1]:
                dedup.append(int(val))
        if dedup[-1] != 0:
            dedup.append(0)
        return dedup

    def _ddim_step(self, x_t: torch.Tensor, eps: torch.Tensor, t: torch.Tensor, t_prev: torch.Tensor) -> tuple:
        """Exact deterministic DDIM reverse step with Table-1 clip_denoised and clean final step."""
        abar_t = self._gather(self.alphas_cumprod, t)
        sqrt_abar_t = torch.sqrt(abar_t)
        sqrt_om_t = torch.sqrt(1.0 - abar_t)

        x0_pred = (x_t - sqrt_om_t * eps) / sqrt_abar_t.clamp_min(1e-8)
        if self.clip_denoised:
            x0_pred = x0_pred.clamp(-1.0, 1.0)

        eps_eff = (x_t - sqrt_abar_t * x0_pred) / sqrt_om_t.clamp_min(1e-8)

        if t_prev[0].item() < 0:
            return x0_pred, x0_pred, eps_eff

        abar_prev = self._gather(self.alphas_cumprod, t_prev)
        x_next = torch.sqrt(abar_prev) * x0_pred + torch.sqrt(1.0 - abar_prev) * eps_eff
        return x_next, x0_pred, eps_eff

    def _schedule_weights(self, t_val: int) -> tuple:
        """Return (lambda_t, omega_t) with smooth Free-Manifold Release below t_release."""
        if self.prior_weight <= 0.0:
            return 0.0, 0.0
        if self.t_release > 0 and t_val <= self.t_release:
            rel = t_val / max(self.t_release, 1)  # 1 at t_release -> 0 at t=0
            lam = 1.0 - (1.0 - self.lamb) * rel
            omega = 1.0 - (1.0 - self.prior_weight) * rel
            return lam, omega
        return self.lamb, self.prior_weight

    def _prepare_target(self, u_01: torch.Tensor, v_01: torch.Tensor) -> tuple:
        """Build the KL barycenter target in [0, 1] (respecting ablation switches)."""
        if not self.use_hetero_precision:
            wu_fine = torch.full_like(u_01[:, :1], 0.5)
            bary_rgb = 0.5 * (u_01 + v_01)
        elif not self.use_guided_pyramid:
            # Single-scale unguided Gaussian-smoothed precision blend (ablation: w/o Guided Pyramid)
            wu_fine, wv_fine = precision_weights(
                u_01, v_01, sharpness_power=2.4, sigma_smooth=3.0, guided_radius=0,
            )
            bary_rgb = wu_fine * u_01 + wv_fine * v_01
        else:
            bary_rgb, wu_fine = multiscale_kl_barycenter(u_01, v_01)

        y_bary, _, _ = rgb_to_ycbcr(bary_rgb)
        if self.use_luma_diffusion and self.preserve_chroma and u_01.shape[1] == 3:
            target_rgb = fuse_chrominance_task_free(u_01, v_01, y_bary, wu_prec=wu_fine, sat_boost=1.0)
        else:
            target_rgb = bary_rgb
        return target_rgb, wu_fine

    @torch.no_grad()
    def fuse(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        return_intermediates: bool = False,
        diagnostics: dict = None,
    ):
        """Fuse two source images u, v of arbitrary native resolution [B, 3, H, W] in [-1, 1]."""
        B, C, H, W = u.shape
        u_hi_01 = ((u + 1.0) * 0.5).clamp(0.0, 1.0)
        v_hi_01 = ((v + 1.0) * 0.5).clamp(0.0, 1.0)

        if (H, W) != (self.model_size, self.model_size):
            u_lo_01 = F.interpolate(
                u_hi_01, size=(self.model_size, self.model_size), mode='bicubic', align_corners=False
            ).clamp(0.0, 1.0)
            v_lo_01 = F.interpolate(
                v_hi_01, size=(self.model_size, self.model_size), mode='bicubic', align_corners=False
            ).clamp(0.0, 1.0)
        else:
            u_lo_01, v_lo_01 = u_hi_01, v_hi_01

        # Step 0: Heteroscedastic Multi-Scale Precision KL Barycenter (generalized Eq. 3-4)
        target_01, wu_lo = self._prepare_target(u_lo_01, v_lo_01)
        m_star = target_01 * 2.0 - 1.0

        # Step 0.5: Exact Heteroscedastic Bayesian Uncertainty Map U(x) & Sensor Noise Level
        u_lo_map, _, _ = compute_bayesian_uncertainty(u_lo_01, v_lo_01, wu_lo)
        sig_n_hi = torch.maximum(estimate_noise_sigma(u_hi_01), estimate_noise_sigma(v_hi_01))
        noise_level = ((sig_n_hi - 0.015) / 0.045).clamp(0.0, 1.0).max().item()

        if self.prior_weight <= 0.0 or self.t_start <= 0:
            diff_256_01 = target_01
        else:
            if self.use_uncertainty_guidance:
                t_start_eff = min(600, self.t_start + int(round(220.0 * noise_level)))
                t_release_eff = self.t_release + int(round(50.0 * noise_level))
                omega_map = (self.omega_min + (self.omega_max - self.omega_min) * u_lo_map).clamp(0.0, 0.85)
                lam_map = (self.lamb + (0.85 - self.lamb) * u_lo_map).clamp(self.lamb, 0.85)
            else:
                t_start_eff = self.t_start
                t_release_eff = self.t_release
                omega_map = torch.full_like(u_lo_map, self.prior_weight)
                lam_map = torch.full_like(u_lo_map, self.lamb)

            ts = self._build_timesteps(t_start_eff)
            ts_next = ts[1:] + [-1]

            t0 = torch.full((B,), ts[0], device=self.device, dtype=torch.long)
            eps_prev = torch.randn_like(m_star)
            x0_prev = m_star.clone()
            x_t = self._gather(self.sqrt_alphas_cumprod, t0) * x0_prev + self._gather(
                self.sqrt_one_minus_alphas_cumprod, t0
            ) * eps_prev

            if diagnostics is not None:
                diagnostics['var_ratios'] = []
                diagnostics['eps_rms'] = []

            iterator = range(len(ts))
            if self.verbose:
                iterator = tqdm(iterator, desc='FreedomDiVe++')

            for idx in iterator:
                t_val = ts[idx]
                tp_val = ts_next[idx]
                t = torch.full((B,), t_val, device=self.device, dtype=torch.long)
                t_prev = torch.full((B,), tp_val, device=self.device, dtype=torch.long)
                frac = t_val / max(t_start_eff, 1)

                sa_t = self._gather(self.sqrt_alphas_cumprod, t)
                som_t = self._gather(self.sqrt_one_minus_alphas_cumprod, t)

                if t_release_eff > 0 and t_val <= t_release_eff:
                    rel = t_val / max(t_release_eff, 1)
                    # Uncertainty-masked release: confident clean edges stay crisp while
                    # conflict/uncertain/noisy regions land freely on the natural-image manifold
                    rel_mask = u_lo_map if self.use_uncertainty_guidance else torch.ones_like(u_lo_map)
                    lam = lam_map + (1.0 - lam_map) * (1.0 - rel) * rel_mask
                    omega_t = omega_map + (1.0 - omega_map) * (1.0 - rel) * rel_mask
                else:
                    lam, omega_t = lam_map, omega_map

                if not self.use_vp_coupling:
                    # Ablation (w/o VP-Coupling): independent-noise NCL mixing (causes variance collapse & OOD UNet)
                    eps_indep = torch.randn_like(m_star)
                    m_t = sa_t * m_star + som_t * eps_indep
                    x_star = lam * x_t + (1.0 - lam) * m_t
                    eps_uncond = self._predict_eps(x_star, t)
                    eps_cond = omega_t * eps_uncond + (1.0 - omega_t) * eps_indep
                    x_t, x0_prev, eps_prev = self._ddim_step(x_star, eps_cond, t, t_prev)
                    continue

                # 1. Variance-Preserving Coupled-Noise NCL + Momentum-Update (Eq. 4, 7, 8)
                sig_star = sa_t * (lam * x0_prev + (1.0 - lam) * m_star)
                gamma_t = self.stochastic_gamma * (frac ** 1.5)
                if gamma_t > 1e-5:
                    eta = torch.randn_like(x_t)
                    c_cur = lam + (1.0 - lam) * math.sqrt(1.0 - gamma_t * gamma_t)
                    c_eta = (1.0 - lam) * gamma_t
                    norm_fac = torch.sqrt(c_cur.pow(2) + c_eta.pow(2))
                    noise_star = (c_cur * eps_prev + c_eta * eta) / norm_fac
                else:
                    noise_star = eps_prev

                x_star = sig_star + som_t * noise_star

                if diagnostics is not None and idx in (0, len(ts) // 2, len(ts) - 1):
                    om = (1.0 - self._gather(self.alphas_cumprod, t)).item()
                    actual_var = (x_star - sig_star).var().item()
                    diagnostics['var_ratios'].append((t_val, actual_var / max(om, 1e-8)))

                # 2. Predictor: Frozen Pretrained Unconditional DDPM Prior Score
                eps_uncond = self._predict_eps(x_star, t)
                if diagnostics is not None and idx in (0, len(ts) // 2, len(ts) - 1):
                    diagnostics['eps_rms'].append((t_val, eps_uncond.pow(2).mean().sqrt().item()))

                # 3. Coherent Analytical Marginal Source Score evaluated at x_star
                eps_src = (x_star - sa_t * m_star) / som_t.clamp_min(1e-8)

                # 4. Heteroscedastic Bayesian Conditional Score Corrector (generalized Eq. 2)
                eps_cond = omega_t * eps_uncond + (1.0 - omega_t) * eps_src

                # 5. Exact DDIM Reverse Step (with Table-1 clip_denoised=True)
                x_t, x0_prev, eps_prev = self._ddim_step(x_star, eps_cond, t, t_prev)

            diff_256_01 = (x_t.clamp(-1.0, 1.0) + 1.0) * 0.5

        # Step 6: Confidence-Gated Residual Multi-Scale De-Gaussianization & Native Restoration
        out_01 = residual_multiscale_degaussian(
            diff_256_01,
            u_hi_01,
            v_hi_01,
            strength=self.degauss_strength,
            detail_boost=self.detail_boost,
            contrast_harmonize=self.contrast_harmonize,
            preserve_chroma=self.preserve_chroma,
            sat_boost=self.sat_boost if self.preserve_chroma else 1.0,
            use_hetero_precision=self.use_hetero_precision,
            use_guided_weights=self.use_guided_pyramid,
            use_uncertainty_gate=self.use_uncertainty_guidance,
        )

        out = out_01 * 2.0 - 1.0
        if return_intermediates:
            return {
                'fused': out,
                'diffusion_256': diff_256_01 * 2.0 - 1.0,
                'barycenter_256': target_01 * 2.0 - 1.0,
            }
        return out


class FreedomDiVeBase(FreedomDiVePlus):
    """Homoscedastic special case of FreedomDiVe (Proposition A.1 in Methodology v3).

    Sets uniform scalar precisions (m* = (u + v) / 2), constant 1/3 prior weight, and
    averaged DoG De-Gaussianization (sigma1=0.5, sigma2=2.0, alpha=1.2) while preserving
    exact timestep alignment, variance-preserving coupled noise, coherent source scores,
    and clip_denoised=True.
    """

    def __init__(
        self,
        model,
        betas=None,
        device: str = 'cuda',
        T: int = 1000,
        ddim_steps: int = 20,
        t_start: int = 500,
        lambda_ncl: float = 0.5,
        dog_alpha: float = 1.2,
        verbose: bool = False,
    ):
        super().__init__(
            model=model,
            betas=betas,
            device=device,
            T=T,
            ddim_steps=ddim_steps,
            t_start=t_start,
            t_release=0,
            lambda_ncl=lambda_ncl,
            prior_weight=1.0 / 3.0,
            stochastic_gamma=0.10,
            clip_denoised=True,
            degauss_strength=0.0,
            detail_boost=0.0,
            contrast_harmonize=0.0,
            use_luma_diffusion=False,
            use_hetero_precision=False,
            use_guided_pyramid=False,
            use_uncertainty_guidance=False,
            preserve_chroma=False,
            verbose=verbose,
        )
        self.dog_alpha = dog_alpha

    def _prepare_target(self, u_01: torch.Tensor, v_01: torch.Tensor) -> tuple:
        return 0.5 * (u_01 + v_01), torch.full_like(u_01[:, :1], 0.5)

    def _schedule_weights(self, t_val: int) -> tuple:
        return self.lamb, 1.0 / 3.0

    @torch.no_grad()
    def fuse(self, u: torch.Tensor, v: torch.Tensor, return_intermediates: bool = False, diagnostics: dict = None):
        H, W = u.shape[-2:]
        diff = super().fuse(u, v, return_intermediates=False, diagnostics=diagnostics)
        diff_01 = ((diff + 1.0) * 0.5).clamp(0.0, 1.0)
        if diff_01.shape[-2:] != (H, W):
            diff_01 = F.interpolate(diff_01, size=(H, W), mode='bicubic', align_corners=False).clamp(0.0, 1.0)
        if self.dog_alpha > 0:
            u_01 = ((u + 1.0) * 0.5).clamp(0.0, 1.0)
            v_01 = ((v + 1.0) * 0.5).clamp(0.0, 1.0)
            dog_u = gaussian_blur_2d(u_01, 0.5) - gaussian_blur_2d(u_01, 2.0)
            dog_v = gaussian_blur_2d(v_01, 0.5) - gaussian_blur_2d(v_01, 2.0)
            diff_01 = (diff_01 + self.dog_alpha * 0.5 * (dog_u + dog_v)).clamp(0.0, 1.0)
        return diff_01 * 2.0 - 1.0
