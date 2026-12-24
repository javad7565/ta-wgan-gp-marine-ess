"""Smoke test for the Gaussian-copula baseline (Task 2.9)."""
import numpy as np

from ship_ess import config
from ship_ess.engine_a.baselines.copula import GaussianCopulaBaseline


def _data(n=24, seed=0):
    rng = np.random.default_rng(seed)
    base = np.cumsum(rng.standard_normal((n, config.EA_T)), axis=1)
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    return base.reshape(n, config.EA_H, config.EA_W).astype(np.float32)


def test_copula_fits_and_samples_within_empirical_range():
    X = _data()
    m = GaussianCopulaBaseline().fit(X)
    s = m.sample(6, seed=1)
    assert s.shape == (6, config.EA_H, config.EA_W)
    assert np.isfinite(s).all()
    # Inverse empirical marginals keep samples inside the observed value range.
    assert s.min() >= X.min() - 1e-6
    assert s.max() <= X.max() + 1e-6


def test_copula_sample_is_seed_reproducible():
    m = GaussianCopulaBaseline().fit(_data())
    s1 = m.sample(4, seed=3)
    s2 = m.sample(4, seed=3)
    assert np.allclose(s1, s2)


def test_copula_preserves_cross_step_correlation_sign():
    # Strongly correlated adjacent steps in -> positive lag-1 correlation out.
    X = _data(n=40)
    m = GaussianCopulaBaseline().fit(X)
    s = m.sample(40, seed=5).reshape(40, -1)
    lag1 = np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in s])
    assert lag1 > 0.0
