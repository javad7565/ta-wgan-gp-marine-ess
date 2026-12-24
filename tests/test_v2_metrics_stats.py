"""Phase 0: metric suite v2, learned metrics, statistics, three-way split."""
import numpy as np
import pytest

from ship_ess.engine_a import metrics_v2 as M2
from ship_ess.engine_a import stats as ST
from ship_ess.engine_a.data.dataset import (
    build_dataset, label_window, split_by_boundaries, temporal_three_way_split,
)
from ship_ess.engine_a.metrics_learned import discriminative_score, predictive_score


def _ar1(n, T, phi, rng):
    x = np.zeros((n, T))
    e = rng.normal(size=(n, T))
    for t in range(1, T):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


# ---------------------------------------------------------------- split
def test_split_by_boundaries_is_leak_free():
    starts = np.arange(0, 1000 - 48 + 1, 24)
    tr, va, te = split_by_boundaries(starts, 48, 600, 800)
    for a, b in [(tr, va), (va, te), (tr, te)]:
        assert not set(a) & set(b)
    assert (starts[tr] + 48 <= 600).all() and (starts[va] >= 600).all()
    assert (starts[va] + 48 <= 800).all() and (starts[te] >= 800).all()


def test_temporal_three_way_split_drops_overlapping_windows():
    tr, va, te = temporal_three_way_split(100, window=48, stride=24, n_val=10, n_test=20)
    assert te[0] == 80 and va[-1] == 78 and tr[-1] == 67     # one gap window each side
    assert len(te) == 20 and len(va) == 10


def test_build_dataset_temporal3_with_custom_fold():
    rng = np.random.default_rng(0)
    speed = np.abs(8 + 3 * rng.standard_normal(24 * 400))
    ds = build_dataset(speed, 5000.0, stride=24, split="temporal3", h=8, w=24,
                       val_frac=0.1, test_frac=0.2)
    assert ds["X"].shape[1:] == (8, 24)
    assert max(ds["idx_train"]) < min(ds["idx_val"]) < min(ds["idx_test"])


# ---------------------------------------------------------------- metrics
def test_acf_matches_ar1_theory():
    rng = np.random.default_rng(0)
    x = _ar1(400, 2000, 0.8, rng)
    acf = M2.mean_acf(x, [1, 2, 3])
    assert np.allclose(acf, [0.8, 0.64, 0.512], atol=0.03)


def test_identical_ensembles_give_zero_errors():
    rng = np.random.default_rng(1)
    x = np.clip(rng.random((50, 192)), 0, 1)
    m = M2.compute_all_v2(x, x.copy(), dt_hours=1.0, fold_w=24, include_scores=False)
    for k in ["w1", "cf_err", "acf_err_48h", "ramp_w1_1h", "psd_2-6h", "lull_w1_h"]:
        assert m[k] == pytest.approx(0.0, abs=1e-12), k
    assert m["seam_ratio"] == pytest.approx(1.0)
    assert np.isnan(m["psd_<2h"])               # no bin below 2 h at hourly resolution


def test_band_psd_detects_a_missing_daily_cycle():
    rng = np.random.default_rng(2)
    t = np.arange(192)
    real = 0.5 + 0.3 * np.sin(2 * np.pi * t / 24) + 0.02 * rng.standard_normal((100, 192))
    gen = 0.5 + 0.02 * rng.standard_normal((100, 192))
    e = M2.band_psd_errors(real, gen, dt_hours=1.0)
    assert e["psd_24-48h"] > 5 * e["psd_2-6h"]          # the 24 h period sits in [24, 48)


def test_seam_ratio_flags_jumps_at_row_ends():
    rng = np.random.default_rng(3)
    real = np.cumsum(0.01 * rng.standard_normal((200, 192)), axis=1) + 0.5
    gen = real.copy()
    seams = np.flatnonzero(M2.seam_positions(192, 24)) + 1
    gen[:, seams[0]:] += 0.0
    for s in seams:                              # add a jump at every seam
        gen[:, s:] += 0.05 * rng.standard_normal((200, 1))
    assert M2.seam_ratio(real, gen, 24) > 5.0
    assert M2.seam_ratio(real, gen, 12) < M2.seam_ratio(real, gen, 24)


def test_run_lengths_known_example():
    x = np.array([[0.0, 0.0, 0.5, 0.0, 0.9, 0.9, 0.9, 0.0]])
    assert sorted(M2.run_lengths(x, 0.1, below=True).tolist()) == [1, 1, 2]
    assert M2.run_lengths(x, 0.8, below=False).tolist() == [3]


def test_scoring_rules_prefer_the_true_distribution():
    rng = np.random.default_rng(4)
    obs = _ar1(60, 48, 0.9, rng)
    good = _ar1(80, 48, 0.9, rng)
    white = rng.normal(scale=obs.std(), size=(80, 48))           # same marginal, no memory
    assert M2.energy_score(good, obs) < M2.energy_score(good + 2.0, obs)
    assert M2.variogram_score(good, obs) < M2.variogram_score(white, obs)


def test_density_coverage_same_vs_shifted():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(300, 4)), rng.normal(size=(300, 4))
    same = M2.density_coverage(a, b)
    shifted = M2.density_coverage(a, b + 3.0)
    assert same["coverage"] > 0.8 and shifted["coverage"] < 0.2


def test_label_consistency():
    x = np.full((4, 192), 0.05)                  # low generation everywhere
    assert M2.label_consistency(x, [4, 4, 4, 0], label_window) == pytest.approx(0.75)


def test_nyquist_split_reports_share_of_bins_above_source_nyquist():
    rng = np.random.default_rng(6)
    x = rng.random((20, 576))
    r = M2.nyquist_split_psd_error(x, x, dt_hours=1 / 12, source_dt_hours=1.0)
    assert r["frac_bins_above_src_nyquist"] == pytest.approx(264 / 288)


def test_learned_scores_run_and_separate_obvious_cases():
    rng = np.random.default_rng(7)
    real = np.clip(_ar1(120, 24, 0.9, rng) * 0.1 + 0.5, 0, 1)
    noise = rng.random((120, 24))
    ds_same = discriminative_score(real, real.copy(), iters=300, seed=0, lr=1e-2)
    ds_diff = discriminative_score(real, noise, iters=300, seed=0, lr=1e-2)
    assert ds_diff > ds_same
    assert predictive_score(real, real, iters=150, seed=0) >= 0.0


# ---------------------------------------------------------------- statistics
def test_holm_known_values():
    adj = ST.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_cliffs_delta_extremes():
    assert ST.cliffs_delta([2, 3], [0, 1]) == 1.0
    assert ST.cliffs_delta([0, 1], [2, 3]) == -1.0


def test_paired_wilcoxon_identical_is_one():
    assert ST.paired_wilcoxon([1, 2, 3], [1, 2, 3]) == 1.0


def test_nemenyi_critical_difference_matches_demsar_table():
    # k = 4 methods, N = 10 datasets: q_0.05 = 2.569 (Demsar 2006, Table 5).
    rng = np.random.default_rng(8)
    out = ST.friedman_nemenyi(rng.random((10, 4)))
    assert out["q_alpha"] == pytest.approx(2.569, abs=0.002)
    assert out["cd"] == pytest.approx(2.569 * np.sqrt(4 * 5 / 60), abs=0.002)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(9)
    real, gen = rng.random((70, 24)), rng.random((70, 24))
    # An unbiased statistic; distances such as W1 are biased upward under
    # resampling, so their percentile interval can sit above the point value.
    stat = lambda r, g: float(g.mean() - r.mean())
    p, lo, hi = ST.bootstrap_ci(stat, real, gen, n_boot=200)
    assert lo <= p <= hi
