"""Smoke test for the 1-D DDPM diffusion baseline (Task 2.9)."""
import numpy as np

from ship_ess import config
from ship_ess.engine_a.baselines.ddpm import DDPM1DBaseline


def _data(n=12, seed=0):
    rng = np.random.default_rng(seed)
    base = np.cumsum(rng.standard_normal((n, config.EA_T)), axis=1)
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    return base.reshape(n, config.EA_H, config.EA_W).astype(np.float32)


def test_ddpm_fits_and_samples_in_range():
    X = _data()
    m = DDPM1DBaseline(n_steps=10)
    hist = m.fit(X, None, n_epochs=2, batch=4, seed=0)
    assert all(np.isfinite(v) for v in hist["loss"])

    s = m.sample(6, seed=1)
    assert s.shape == (6, config.EA_H, config.EA_W)
    assert np.isfinite(s).all()
    assert s.min() >= 0.0 and s.max() <= 1.0      # clamped to data range


def test_ddpm_training_reduces_noise_prediction_loss():
    X = _data(n=8)
    m = DDPM1DBaseline(n_steps=10)
    hist = m.fit(X, None, n_epochs=30, batch=4, seed=0)
    half = len(hist["loss"]) // 2
    assert np.mean(hist["loss"][half:]) < np.mean(hist["loss"][:half])
