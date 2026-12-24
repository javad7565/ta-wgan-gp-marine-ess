"""Tests for the leak-free temporal-block split (avoids temporal leakage)."""
import numpy as np

from ship_ess.engine_a.data.dataset import build_dataset


def test_temporal_split_prevents_window_time_overlap():
    speed = np.random.default_rng(0).random(576 * 30)
    stride = 288
    ds = build_dataset(speed, rated_kw=100.0, stride=stride,
                       split="temporal", val_frac=0.25)
    tr, va = ds["idx_train"], ds["idx_val"]
    window = ds["window"]

    # Train strictly precedes val, and the last train window ends no later than
    # the first val window starts -> no shared timesteps.
    assert tr.max() < va.min()
    train_end_t = tr.max() * stride + window
    val_start_t = va.min() * stride
    assert train_end_t <= val_start_t


def test_temporal_split_is_deterministic_and_covers_disjoint_sets():
    speed = np.random.default_rng(1).random(576 * 30)
    a = build_dataset(speed, rated_kw=100.0, stride=288, split="temporal")
    b = build_dataset(speed, rated_kw=100.0, stride=288, split="temporal")
    assert np.array_equal(a["idx_train"], b["idx_train"])
    assert np.array_equal(a["idx_val"], b["idx_val"])
    assert set(a["idx_train"]).isdisjoint(set(a["idx_val"]))


def test_random_split_remains_default():
    speed = np.random.default_rng(2).random(576 * 20)
    ds = build_dataset(speed, rated_kw=100.0, stride=288)
    # Default random split: train and val interleave in time (not a clean block).
    assert set(ds["idx_train"]).isdisjoint(set(ds["idx_val"]))
    assert len(ds["idx_train"]) + len(ds["idx_val"]) == ds["X"].shape[0]
