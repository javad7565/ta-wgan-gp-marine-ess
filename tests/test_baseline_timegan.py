"""Smoke test for the TimeGAN baseline (Task 2.9)."""
import numpy as np

from ship_ess import config
from ship_ess.engine_a.baselines.timegan import TimeGANBaseline


def _data(n=8, seed=0):
    rng = np.random.default_rng(seed)
    base = np.cumsum(rng.standard_normal((n, config.EA_T)), axis=1)
    base = (base - base.min()) / (np.ptp(base) + 1e-9)
    return base.reshape(n, config.EA_H, config.EA_W).astype(np.float32)


def test_timegan_fits_and_samples_in_range():
    X = _data()
    m = TimeGANBaseline(hidden=16, z_dim=16)
    hist = m.fit(X, None, n_epochs=1, batch=4, seed=0)
    # All phase losses (embedding, supervised, generator, discriminator) finite.
    for key, vals in hist.items():
        assert all(np.isfinite(v) for v in vals), key

    s = m.sample(5, seed=1)
    assert s.shape == (5, config.EA_H, config.EA_W)
    assert np.isfinite(s).all()
    assert s.min() >= 0.0 and s.max() <= 1.0       # recovery ends in sigmoid


def test_timegan_reports_all_training_phases():
    m = TimeGANBaseline(hidden=16, z_dim=16)
    hist = m.fit(_data(), None, n_epochs=1, batch=4, seed=0)
    assert set(hist) >= {"emb", "sup", "g", "d"}
