"""Engine A baseline comparators subpackage.

Each baseline exposes the same ``fit(X, y, ...)`` / ``sample(n, ...)`` interface
so the experiment runners can train and evaluate them uniformly.

Earlier baselines (kept unchanged so the earlier tables stay reproducible):
``WGANGPBaseline`` (trained without the cosine schedule),
``DDPM1DBaseline`` (forward process never reaches noise),
``TimeGANBaseline`` (under-trained at the earlier budget).
experiments use the shared trainer for every GAN variant
(``experiment_v2``), ``DDPMUNet1DBaseline`` and the resampling baselines.
"""
from .wgan_gp import WGANGPBaseline
from .copula import GaussianCopulaBaseline
from .ddpm import DDPM1DBaseline
from .timegan import TimeGANBaseline
from .ddpm_unet import DDPMUNet1DBaseline
from .bootstrap import HistoricalSampler, StationaryBootstrap

__all__ = [
    "WGANGPBaseline",
    "GaussianCopulaBaseline",
    "DDPM1DBaseline",
    "TimeGANBaseline",
    "DDPMUNet1DBaseline",
    "HistoricalSampler",
    "StationaryBootstrap",
]
