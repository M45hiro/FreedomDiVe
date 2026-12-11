"""FreedomDiVe: Task-Free Image Fusion via Marginal Distribution-based Diffusion Variational Estimation.

Official implementation extended to the general heteroscedastic Gaussianization formulation.
"""

from .core import FreedomDiVePlus, FreedomDiVeBase, linear_beta_schedule
from .unet import create_adm_unet
from .precision import (
    compute_local_precision,
    precision_weights,
    multiscale_kl_barycenter,
    estimate_noise_sigma,
    compute_bayesian_uncertainty,
)
from .degauss import (
    bayes_shrink_band,
    residual_multiscale_degaussian,
    envelope_contrast_harmonize,
    fuse_chrominance_task_free,
)
from .metrics import evaluate_pair, summarize_metrics, metric_psnr

FreedomDiVe = FreedomDiVePlus

__all__ = [
    'FreedomDiVe',
    'FreedomDiVePlus',
    'FreedomDiVeBase',
    'linear_beta_schedule',
    'create_adm_unet',
    'compute_local_precision',
    'precision_weights',
    'multiscale_kl_barycenter',
    'estimate_noise_sigma',
    'compute_bayesian_uncertainty',
    'bayes_shrink_band',
    'residual_multiscale_degaussian',
    'envelope_contrast_harmonize',
    'fuse_chrominance_task_free',
    'evaluate_pair',
    'summarize_metrics',
    'metric_psnr',
]
__version__ = '3.0.0'
