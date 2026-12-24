"""Metric suite v2 for the study (Phase 0.6).

Fixes the measurement problems found in the earlier metrics:

* temporal metrics are defined in *hours* through ``dt_hours``, cover lags up
  to two days, and never include lag 0;
* the spectrum is compared per period band (``band_psd_errors``) with a plain
  log, so a band above the source data's Nyquist frequency can be reported
  separately instead of dominating one average;
* persistence (lull / surplus durations), fold diagnostics (seam ratio,
  fold-harmonic error), proper scoring rules (energy and variogram scores),
  coverage (density / coverage) and label consistency are added.

All functions take arrays of shape ``(N, ...)``; trailing dimensions are
flattened to a length-``T`` sequence. Pure NumPy/SciPy and deterministic.
Learned metrics (discriminative / predictive score) are in
``metrics_learned.py``.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

DEFAULT_BANDS_H = (
    (">48h", 48.0, np.inf),
    ("24-48h", 24.0, 48.0),
    ("12-24h", 12.0, 24.0),
    ("6-12h", 6.0, 12.0),
    ("2-6h", 2.0, 6.0),
    ("<2h", 0.0, 2.0),
)


def _flat(X):
    X = np.asarray(X, dtype=float)
    return X.reshape(X.shape[0], -1)


def _steps(hours, dt_hours):
    return max(1, int(round(hours / dt_hours)))


# ---------------------------------------------------------------- marginal
def w1_values(real, gen):
    """1-Wasserstein distance between pooled values."""
    return float(wasserstein_distance(_flat(real).ravel(), _flat(gen).ravel()))


def capacity_factor_error(real, gen):
    """|mean generated power - mean real power| (normalized power units)."""
    return float(abs(_flat(gen).mean() - _flat(real).mean()))


# ---------------------------------------------------------------- temporal
def mean_acf(X, lags):
    """Ensemble mean of per-sequence biased autocorrelations at ``lags`` (steps)."""
    X = _flat(X)
    X = X - X.mean(axis=1, keepdims=True)
    denom = (X * X).sum(axis=1)
    denom[denom == 0] = np.nan
    T = X.shape[1]
    out = np.array([np.nanmean((X[:, : T - k] * X[:, k:]).sum(axis=1) / denom)
                    for k in lags])
    return out


def acf_error(real, gen, dt_hours, max_lag_h=48.0):
    """Mean |ACF_real - ACF_gen| over lags 1 step .. ``max_lag_h`` hours."""
    T = _flat(real).shape[1]
    L = min(_steps(max_lag_h, dt_hours), T - 1)
    lags = np.arange(1, L + 1)
    return float(np.mean(np.abs(mean_acf(real, lags) - mean_acf(gen, lags))))


def ramp_w1(real, gen, horizon_steps):
    """W1 between the distributions of ``horizon_steps``-step increments."""
    r, g = _flat(real), _flat(gen)
    k = horizon_steps
    return float(wasserstein_distance((r[:, k:] - r[:, :-k]).ravel(),
                                      (g[:, k:] - g[:, :-k]).ravel()))


def ramp_w1_multi(real, gen, dt_hours, horizons_h=(1.0, 3.0, 6.0)):
    return {f"ramp_w1_{h:g}h": ramp_w1(real, gen, _steps(h, dt_hours)) for h in horizons_h}


def mean_psd(X):
    """Ensemble-mean power spectrum of mean-removed sequences (all rfft bins)."""
    X = _flat(X)
    F = np.fft.rfft(X - X.mean(axis=1, keepdims=True), axis=1)
    return (np.abs(F) ** 2).mean(axis=0)


def _log_psd_pair(real, gen):
    sr, sg = mean_psd(real), mean_psd(gen)
    eps = 1e-9 * sr[1:].mean() + 1e-300     # scale-aware floor, avoids log(0)
    return np.log(sr + eps), np.log(sg + eps)


def band_psd_errors(real, gen, dt_hours, bands=DEFAULT_BANDS_H):
    """Mean |log PSD_real - log PSD_gen| inside each period band (hours).
    Bands with no rfft bin (e.g. "<2h" on hourly data) are NaN."""
    T = _flat(real).shape[1]
    f = np.fft.rfftfreq(T, d=dt_hours)                    # cycles per hour
    with np.errstate(divide="ignore"):
        period = np.where(f > 0, 1.0 / f, np.inf)
    lr, lg = _log_psd_pair(real, gen)
    d = np.abs(lr - lg)
    out = {}
    for name, lo, hi in bands:
        m = (f > 0) & (period >= lo) & (period < hi)
        out[f"psd_{name}"] = float(d[m].mean()) if m.any() else float("nan")
    return out


def nyquist_split_psd_error(real, gen, dt_hours, source_dt_hours):
    """Spectral error below / above the Nyquist frequency of the *source* data.
    On data interpolated from ``source_dt_hours`` to ``dt_hours``, the part above
    measures the interpolation kernel, not wind dynamics."""
    T = _flat(real).shape[1]
    f = np.fft.rfftfreq(T, d=dt_hours)
    f_nyq = 0.5 / source_dt_hours
    lr, lg = _log_psd_pair(real, gen)
    d = np.abs(lr - lg)
    below = (f > 0) & (f <= f_nyq)
    above = f > f_nyq
    return {"psd_below_src_nyquist": float(d[below].mean()) if below.any() else float("nan"),
            "psd_above_src_nyquist": float(d[above].mean()) if above.any() else float("nan"),
            "frac_bins_above_src_nyquist": float(above.sum() / max(1, (f > 0).sum()))}


# ---------------------------------------------------------------- fold diagnostics
def seam_positions(T, W):
    """Increment indices t (x[t+1]-x[t], t = 0..T-2) that cross a row end of a
    fold of width W, i.e. t = W-1, 2W-1, ..."""
    t = np.arange(T - 1)
    return (t % W) == (W - 1)


def _position_w1(dr, dg):
    """W1 between real and generated increments at each position t, divided by
    the real spread (std) at t, shape (T-1,). Every position uses the same N
    windows, so the finite-sample W1 bias is the same at every position."""
    e = np.array([wasserstein_distance(dr[:, t], dg[:, t]) for t in range(dr.shape[1])])
    sd = dr.std(axis=0)
    sd[sd <= 0] = np.nan
    return e / sd


def _seam_control(T, W, steps_per_hour=None):
    """(seam mask, control mask) over increment positions. Default control: all
    interior positions. With ``steps_per_hour`` = P > 1 and W a multiple of P,
    the control is the interior positions in the same within-hour slot as the
    seams (e.g. M5: seams and controls are both the :55->:00 step), which
    removes sub-hourly structure of the data from the comparison."""
    m = seam_positions(T, W)
    t = np.arange(T - 1)
    if steps_per_hour and steps_per_hour > 1:
        P = int(steps_per_hour)
        if W % P or W <= P:
            raise ValueError(f"slot matching needs W ({W}) to be a multiple of P ({P}), W > P")
        return m, (~m) & (t % P == (W - 1) % P)
    return m, ~m


def seam_ratio(real, gen, W, steps_per_hour=None):
    """Fold-seam excess error (H1): mean position-wise increment error at the
    row ends of the fold divided by the mean at interior positions.

    ~1 when the generator treats seams like any other step; >1 when it errs
    more across row ends. Errors are computed per position with equal sample
    size and scaled by the real increment spread at that position (seams sit
    at one hour of day), so a perfect generator gives ~1. The earlier pooled
    version compared 7 seam samples against 184 interior samples per window and
    was biased upward (historical windows scored 4.3); see
    :func:`seam_ratio_floor` for the real-data reference.

    ``steps_per_hour`` switches to the slot-matched control (see
    :func:`_seam_control`); needed for 5-min data whose fold seams fall on the
    hour, because measured Energinet increments across the hour are ~1.9x
    larger than within the hour.
    """
    r, g = _flat(real), _flat(gen)
    if r.shape[0] != g.shape[0]:
        n = min(r.shape[0], g.shape[0])
        r, g = r[:n], g[:n]
    T = r.shape[1]
    m, ctrl = _seam_control(T, W, steps_per_hour)
    e = _position_w1(np.diff(r, axis=1), np.diff(g, axis=1))
    seam, inner = np.nanmean(e[m]), np.nanmean(e[ctrl])
    return float(seam / inner) if inner > 0 else float("inf") if seam > 0 else 1.0


def seam_ratio_floor(real, W, n_splits=20, seed=0, band=False, steps_per_hour=None):
    """Null reference for :func:`seam_ratio`: the ratio between two random
    halves of the real windows, over ``n_splits`` splits. Both halves come from
    the same distribution, so the spread shows how far from 1 a ratio can fall
    by chance with only ``T/W - 1`` seam positions. Returns the median, or
    ``(median, q05, q95)`` with ``band=True``; claim a seam effect only above q95.
    """
    r = _flat(real)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_splits):
        p = rng.permutation(len(r))
        h = len(r) // 2
        out.append(seam_ratio(r[p[:h]], r[p[h:2 * h]], W, steps_per_hour))
    med = float(np.median(out))
    if band:
        return med, float(np.quantile(out, 0.05)), float(np.quantile(out, 0.95))
    return med


def fold_harmonic_error(real, gen, W, steps_per_hour=None):
    """Spectral error at the fold frequency T/W and its harmonics, and its ratio
    to the median error at all other non-DC bins (the 'fold excess').

    With ``steps_per_hour`` = P > 1 also returns ``fold_excess_nonhourly``: fold
    harmonics that are also hourly harmonics (bin multiples of T/P) are dropped,
    and hourly bins are left out of the reference. Needed for 5-min data with a
    24-step fold (2-h rows): every even fold harmonic is an hourly harmonic, where
    measured data carry their own structure.
    """
    r = _flat(real)
    T = r.shape[1]
    lr, lg = _log_psd_pair(real, gen)
    d = np.abs(lr - lg)
    base = T // W                                        # bins per fold cycle
    idx = np.arange(base, T // 2 + 1, base)
    mask = np.zeros_like(d, dtype=bool)
    mask[idx] = True
    other = ~mask
    other[0] = False
    harm = float(d[mask].mean()) if mask.any() else float("nan")
    ref = float(np.median(d[other])) if other.any() else float("nan")
    out = {"fold_harmonic_err": harm,
           "fold_excess": harm / ref if ref and np.isfinite(ref) else float("nan")}
    if steps_per_hour and steps_per_hour > 1:
        hb = T // int(steps_per_hour)                    # bin of the 1-h period
        hourly = np.zeros_like(mask)
        hourly[np.arange(hb, T // 2 + 1, hb)] = True
        m2, o2 = mask & ~hourly, other & ~hourly
        h2 = float(d[m2].mean()) if m2.any() else float("nan")
        r2 = float(np.median(d[o2])) if o2.any() else float("nan")
        out["fold_excess_nonhourly"] = h2 / r2 if r2 and np.isfinite(r2) else float("nan")
    return out


# ---------------------------------------------------------------- persistence
def run_lengths(X, thr, below=True):
    """Lengths (steps) of maximal runs with x < thr (``below``) or x > thr.
    Runs cut by the window edges are included (censored) for both real and
    generated data alike."""
    X = _flat(X)
    cond = X < thr if below else X > thr
    out = []
    for row in cond:
        if not row.any():
            continue
        padded = np.concatenate([[False], row, [False]]).astype(np.int8)
        d = np.diff(padded)
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        out.append(ends - starts)
    return np.concatenate(out) if out else np.array([], dtype=int)


def duration_w1(real, gen, dt_hours, thr, below=True):
    """W1 (hours) between run-length distributions; NaN if either side has no run."""
    a, b = run_lengths(real, thr, below), run_lengths(gen, thr, below)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(wasserstein_distance(a * dt_hours, b * dt_hours))


# ---------------------------------------------------------------- scoring rules
def _pairwise_l2(A, B):
    return cdist(A, B, metric="euclidean")


def energy_score(gen, obs):
    """Energy score of the generated ensemble, averaged over observed windows
    (Gneiting & Raftery, 2007). Lower is better; its expectation over
    observations is minimized when the generated and real distributions match."""
    G, O = _flat(gen), _flat(obs)
    term1 = _pairwise_l2(O, G).mean(axis=1)              # E||g - x|| per obs
    term2 = 0.5 * _pairwise_l2(G, G).mean()              # 0.5 E||g - g'||
    return float((term1 - term2).mean())


def variogram_score(gen, obs, p=0.5, max_lag=None):
    """Variogram score of order p (Scheuerer & Hamill, 2015), unit weights over
    all pairs with lag <= ``max_lag`` (default: all), averaged over observations."""
    G, O = _flat(gen), _flat(obs)
    T = G.shape[1]
    L = T - 1 if max_lag is None else min(max_lag, T - 1)
    total = np.zeros(O.shape[0])
    for lag in range(1, L + 1):
        vg = (np.abs(G[:, lag:] - G[:, :-lag]) ** p).mean(axis=0)     # (T-lag,)
        vo = np.abs(O[:, lag:] - O[:, :-lag]) ** p                    # (N, T-lag)
        total += ((vo - vg) ** 2).sum(axis=1)
    return float(total.mean())


# ---------------------------------------------------------------- coverage, labels
def summary_features(X, low=0.1):
    """Per-window features for density/coverage: mean, std, mean |1-step ramp|,
    lag-1 autocorrelation, range, fraction of time below ``low``."""
    X = _flat(X)
    Xc = X - X.mean(axis=1, keepdims=True)
    den = (Xc * Xc).sum(axis=1)
    ac1 = np.where(den > 0, (Xc[:, :-1] * Xc[:, 1:]).sum(axis=1) / np.where(den > 0, den, 1), 0.0)
    return np.stack([X.mean(1), X.std(1), np.abs(np.diff(X, axis=1)).mean(1), ac1,
                     X.max(1) - X.min(1), (X < low).mean(1)], axis=1)


def density_coverage(real_feats, gen_feats, k=5):
    """Density and coverage of Naeem et al. (2020) on given feature vectors
    (standardized with the real-feature statistics)."""
    R, G = np.asarray(real_feats, float), np.asarray(gen_feats, float)
    mu, sd = R.mean(0), R.std(0)
    sd[sd == 0] = 1.0
    R, G = (R - mu) / sd, (G - mu) / sd
    drr = _pairwise_l2(R, R)
    radii = np.sort(drr, axis=1)[:, k]                   # k-th NN (index 0 is self)
    drg = _pairwise_l2(R, G)                             # (N_real, N_gen)
    inside = drg <= radii[:, None]
    density = inside.sum() / (k * G.shape[0])
    coverage = (drg.min(axis=1) <= radii).mean()
    return {"density": float(density), "coverage": float(coverage)}


def label_consistency(gen, gen_labels, label_fn):
    """Agreement between the conditioning label and the label ``label_fn``
    assigns to each generated window, averaged over windows.

    Integer labels: fraction of exact matches. Label compositions (fraction of
    48-h blocks per class): 1 - total-variation distance, i.e. the share of
    blocks that can be matched by class; for one block this is the exact match.
    """
    G = _flat(gen)
    want = np.asarray(gen_labels)
    got = np.array([label_fn(g) for g in G])
    if want.ndim == 2:
        return float(1.0 - 0.5 * np.abs(got - want).sum(axis=1).mean())
    return float((got == want).mean())


# ---------------------------------------------------------------- wrapper
def compute_all_v2(real, gen, dt_hours, fold_w=None, gen_labels=None, label_fn=None,
                   source_dt_hours=None, lull_thr=0.1, surplus_thr=0.8,
                   vs_max_lag_h=48.0, include_scores=True):
    """Every v2 metric as one flat dict (keys are stable column names)."""
    out = {"w1": w1_values(real, gen),
           "cf_err": capacity_factor_error(real, gen),
           "acf_err_48h": acf_error(real, gen, dt_hours, 48.0)}
    out.update(ramp_w1_multi(real, gen, dt_hours))
    out.update(band_psd_errors(real, gen, dt_hours))
    if source_dt_hours is not None and source_dt_hours > dt_hours:
        out.update(nyquist_split_psd_error(real, gen, dt_hours, source_dt_hours))
    out["lull_w1_h"] = duration_w1(real, gen, dt_hours, lull_thr, below=True)
    out["surplus_w1_h"] = duration_w1(real, gen, dt_hours, surplus_thr, below=False)
    if fold_w is not None:
        out["seam_ratio"] = seam_ratio(real, gen, fold_w)
        (out["seam_ratio_real_floor"], out["seam_ratio_null_q05"],
         out["seam_ratio_null_q95"]) = seam_ratio_floor(real, fold_w, band=True)
        P = int(round(1.0 / dt_hours))
        if P > 1 and fold_w % P == 0 and fold_w > P:
            out["seam_ratio_slot"] = seam_ratio(real, gen, fold_w, P)
            (out["seam_ratio_slot_floor"], out["seam_ratio_slot_null_q05"],
             out["seam_ratio_slot_null_q95"]) = seam_ratio_floor(real, fold_w, band=True,
                                                                steps_per_hour=P)
        out.update(fold_harmonic_error(real, gen, fold_w, P if P > 1 else None))
    if include_scores:
        out["energy_score"] = energy_score(gen, real)
        out["variogram_score"] = variogram_score(gen, real, 0.5,
                                                 _steps(vs_max_lag_h, dt_hours))
    out.update(density_coverage(summary_features(real), summary_features(gen)))
    if gen_labels is not None and label_fn is not None:
        out["label_consistency"] = label_consistency(gen, gen_labels, label_fn)
    return out
