"""Phase 0: new baselines and the experiment runner (tiny CPU configs)."""
import json
import os

import numpy as np
import pytest

from ship_ess.engine_a.baselines import (
    DDPMUNet1DBaseline, HistoricalSampler, StationaryBootstrap,
)
from ship_ess.engine_a.baselines.bootstrap import series_from_windows
from ship_ess.engine_a.baselines.ddpm import DDPM1DBaseline
from ship_ess.engine_a.baselines.ddpm_unet import cosine_alpha_bar
from ship_ess.engine_a.data.dataset import label_window, temporal_three_way_split
from ship_ess.engine_a.experiment_v2 import run_one, sample_labels


def _tiny_dataset(n=60, h=8, w=24, seed=0):
    rng = np.random.default_rng(seed)
    T = h * w
    stride = 24
    series = np.clip(np.cumsum(0.05 * rng.standard_normal(stride * (n - 1) + T)) % 1.0, 0, 1)
    X = np.stack([series[i * stride: i * stride + T] for i in range(n)]).astype(np.float32)
    y = np.array([label_window(x) for x in X])
    tr, va, te = temporal_three_way_split(n, T, stride, n_val=8, n_test=12)
    return {"X": X.reshape(n, h, w), "y": y, "idx_train": tr, "idx_val": va, "idx_test": te,
            "meta": {"site": "synthetic", "setting": "H8", "h": h, "w": w,
                     "dt_hours": 1.0, "stride": stride}}


def test_eaai_ddpm_schedule_defect_and_cosine_fix():
    old = DDPM1DBaseline()
    assert float(old.alpha_bar[-1]) > 0.3          # documented defect
    _, ab = cosine_alpha_bar(500)
    assert float(ab[-1]) < 1e-3


def test_ddpm_unet_fit_and_sample_shapes():
    rng = np.random.default_rng(0)
    m = DDPMUNet1DBaseline(192, h=8, w=24, n_steps=20)
    m.fit(rng.random((16, 8, 24)), n_epochs=1, batch=8)
    x = m.sample(5, seed=0)
    assert x.shape == (5, 8, 24) and x.min() >= 0 and x.max() <= 1


def test_historical_sampler_returns_training_windows_of_requested_class():
    X = np.arange(30, dtype=float).reshape(10, 3)
    y = np.array([0] * 5 + [1] * 5)
    s = HistoricalSampler().fit(X, y)
    out = s.sample(6, y=np.array([1] * 6), seed=0)
    assert all(row.tolist() in X[5:].tolist() for row in out)


def test_stationary_bootstrap_uses_series_values_and_shape():
    X = np.stack([np.arange(i * 4, i * 4 + 8) for i in range(5)]).astype(float)
    assert series_from_windows(X, 4).tolist() == list(range(24))
    sb = StationaryBootstrap(mean_block=3).fit(X, stride=4)
    out = sb.sample(7, seed=1)
    assert out.shape == (7, 8) and set(out.ravel()) <= set(range(24))


def test_train_prior_labels_ignore_evaluation_labels():
    ytr = np.array([0, 0, 4, 4, 4, 4])
    a = sample_labels("train_prior", ytr, np.array([1, 1, 1]), 3, seed=5)
    b = sample_labels("train_prior", ytr, np.array([3, 3, 3]), 3, seed=5)
    assert np.array_equal(a, b) and set(a) <= {0, 4}


@pytest.mark.parametrize("name", ["V0", "V1", "V7", "B1_hist", "B1_sb", "B2_copula"])
def test_run_one_writes_record_and_samples(tmp_path, name):
    data = _tiny_dataset()
    rec = run_one(data, name, seed=0, out_dir=str(tmp_path), epochs=1, batch=16,
                  n_critic=1, include_scores=False)
    assert rec["model"] == name and rec["n_eval"] == len(data["idx_test"])
    assert os.path.exists(tmp_path / name / "seed0.json")
    z = np.load(tmp_path / name / "seed0.npz")
    assert z["gen"].shape == (len(data["idx_test"]), 8, 24)
    with open(tmp_path / name / "seed0.json") as f:
        assert "acf_err_48h" in json.load(f)["metrics"]


def test_run_one_is_deterministic(tmp_path):
    data = _tiny_dataset()
    a = run_one(data, "V1", 3, str(tmp_path / "a"), epochs=1, batch=16, n_critic=1,
                include_scores=False)
    b = run_one(data, "V1", 3, str(tmp_path / "b"), epochs=1, batch=16, n_critic=1,
                include_scores=False)
    for k, v in a["metrics"].items():
        assert v == pytest.approx(b["metrics"][k], nan_ok=True), k
