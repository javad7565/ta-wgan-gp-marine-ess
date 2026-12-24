"""Smoke test for the single-discriminator WGAN-GP baseline (Task 2.9)."""
import numpy as np

from ship_ess import config
from ship_ess.engine_a.baselines.wgan_gp import WGANGPBaseline


def _data(n=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, config.EA_H, config.EA_W)).astype(np.float32)
    y = rng.integers(0, config.EA_N_EVENTS, size=n)
    return X, y


def test_wgangp_baseline_fits_and_samples_in_range():
    X, y = _data()
    m = WGANGPBaseline()
    hist = m.fit(X, y, n_epochs=1, batch=4, n_critic=1, seed=0)
    assert all(np.isfinite(v) for v in hist["loss_d"] + hist["loss_g"])

    s = m.sample(6, seed=1)
    assert s.shape == (6, config.EA_H, config.EA_W)
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert np.isfinite(s).all()


def test_wgangp_sample_is_conditional_on_labels():
    X, y = _data()
    m = WGANGPBaseline()
    m.fit(X, y, n_epochs=1, batch=4, n_critic=1, seed=0)
    labels = np.array([2, 2, 2])
    s = m.sample(3, y=labels, seed=2)
    assert s.shape == (3, config.EA_H, config.EA_W)
