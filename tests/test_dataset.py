import numpy as np
from ship_ess.engine_a.data.dataset import label_window, build_dataset
from ship_ess import config


def test_label_window_each_class():
    n = config.EA_T
    assert label_window(np.full(n, 0.05)) == 4                     # low gen
    noisy = np.tile([0.1, 0.9], n // 2)                            # high std
    assert label_window(noisy) == 3
    assert label_window(np.linspace(0.3, 0.9, n)) == 1             # +ramp
    assert label_window(np.linspace(0.9, 0.3, n)) == 2             # -ramp
    assert label_window(np.full(n, 0.5)) == 0                      # steady


def test_build_dataset_shapes_and_normalization():
    rng = np.random.default_rng(0)
    speed = rng.uniform(0, 20, size=config.EA_T * 6)               # ~6 windows
    ds = build_dataset(speed, rated_kw=100.0)
    N = ds["X"].shape[0]
    assert ds["X"].shape == (N, config.EA_H, config.EA_W)
    assert ds["X"].dtype == np.float32
    assert ds["X"].min() >= 0.0 and ds["X"].max() <= 1.0
    assert ds["y"].shape == (N,)
    assert set(np.unique(ds["y"])).issubset({0, 1, 2, 3, 4})
    assert ds["window"] == config.EA_T


def test_build_dataset_split_disjoint_and_deterministic():
    speed = np.linspace(0, 20, config.EA_T * 8)
    a = build_dataset(speed, rated_kw=100.0, seed=42)
    b = build_dataset(speed, rated_kw=100.0, seed=42)
    N = a["X"].shape[0]
    tr, va = a["idx_train"], a["idx_val"]
    assert set(tr).isdisjoint(set(va))                             # disjoint
    assert sorted(np.concatenate([tr, va])) == list(range(N))       # cover all
    assert np.array_equal(a["idx_train"], b["idx_train"])           # deterministic
    assert np.array_equal(a["X"], b["X"])


def test_window_must_equal_h_times_w():
    import pytest
    with pytest.raises(ValueError):
        build_dataset(np.zeros(1000), rated_kw=100.0, window=500)   # 500 != 24*24
