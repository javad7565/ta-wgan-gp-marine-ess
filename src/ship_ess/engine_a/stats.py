"""Statistical protocol for the study (Phase 0.6).

* ``bootstrap_ci``      block-bootstrap confidence interval of a metric over test
                        windows (blocks of consecutive windows respect overlap).
* ``paired_wilcoxon``   two models compared over seeds at one site.
* ``holm``              Holm step-down correction within a table.
* ``cliffs_delta``      effect size.
* ``friedman_nemenyi``  ranking across sites/datasets with the Nemenyi critical
                        difference (Demsar, 2006).
* ``pooled_log_ratio``  two models compared over paired (site, seed) runs: Wilcoxon
                        test on the log-ratios of an error metric pooled over sites
                        and seeds, the median ratio, the paired dominance and the
                        per-site win counts (the protocol of the paper).
"""
import numpy as np
from scipy import stats


def moving_block_indices(n, block_len, rng):
    """Indices of a moving-block bootstrap sample of length n."""
    block_len = max(1, min(block_len, n))
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n - block_len + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_len)[None, :]).ravel()
    return idx[:n]


def bootstrap_ci(stat_fn, real, gen, n_boot=500, block_len=7, alpha=0.05, seed=0):
    """Percentile CI of ``stat_fn(real, gen)``. Real test windows are resampled in
    moving blocks of ``block_len`` consecutive windows (e.g. 7 one-day-stride
    windows = one week); generated windows, which are independent draws, are
    resampled iid. Returns ``(point, lo, hi)``.

    Note: distance metrics (W1, energy score, ...) are biased upward under
    resampling because resampled sets contain duplicates, so their percentile
    interval can lie above the point value. Report such intervals as the
    sampling spread of the metric, and compare models through paired per-seed
    tests (``paired_wilcoxon``) rather than overlapping intervals."""
    rng = np.random.default_rng(seed)
    real, gen = np.asarray(real), np.asarray(gen)
    point = stat_fn(real, gen)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        ir = moving_block_indices(len(real), block_len, rng)
        ig = rng.integers(0, len(gen), size=len(gen))
        vals[b] = stat_fn(real[ir], gen[ig])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def cliffs_delta(a, b):
    """Cliff's delta: P(a > b) - P(a < b), in [-1, 1]."""
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return float((np.sign(a - b)).mean())


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank test on paired samples (e.g. per-seed
    metrics of two models). Returns p = 1.0 when all differences are zero."""
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvals):
    """Holm-adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def friedman_nemenyi(scores, lower_is_better=True, alpha=0.05):
    """Friedman test and Nemenyi critical difference.

    ``scores``: array (n_datasets, n_methods). Returns a dict with the mean rank
    of each method (1 = best), the Friedman p-value and the critical difference
    CD = q_alpha * sqrt(k (k+1) / (6 N)), q_alpha from the studentized range
    distribution divided by sqrt(2).
    """
    S = np.asarray(scores, float)
    N, k = S.shape
    ranks = np.vstack([stats.rankdata(row if lower_is_better else -row) for row in S])
    p = float(stats.friedmanchisquare(*S.T).pvalue) if k >= 3 else float("nan")
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = float(q * np.sqrt(k * (k + 1) / (6.0 * N)))
    return {"mean_ranks": ranks.mean(axis=0), "p_friedman": p, "cd": cd, "q_alpha": float(q)}


def paired_dominance(a, b):
    """Paired effect size: P(a < b) - P(a > b) over the pairs, in [-1, 1].
    Positive = a has the lower (better) error more often. This is Cliff's delta
    of the paired differences against zero; unlike the unpaired ``cliffs_delta``,
    it does not mix the scale of easy and hard sites."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.mean(d < 0) - np.mean(d > 0))


def pooled_log_ratio(a, b, groups=None):
    """Compare error metric ``a`` (model) with ``b`` (reference) over paired runs.

    ``a``, ``b``: per-run values of a positive error metric, paired by (site, seed).
    ``groups``: site label of each pair, for the per-site win counts.
    Pairs where either value is missing, non-finite or <= 0 are dropped.

    Returns a dict:
      n             pairs used
      ratio         exp(median log(a/b)); < 1 means the model has the lower error
      p             two-sided Wilcoxon signed-rank p-value of log(a/b) against 0
                    (1.0 when all log-ratios are zero, nan when n < 2)
      dominance     ``paired_dominance(a, b)``
      wins, sites   number of sites at which the model's median over seeds is
                    lower than the reference's, out of the sites with pairs
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    a, b = a[ok], b[ok]
    lr = np.log(a) - np.log(b)
    n = len(lr)
    out = {"n": n, "ratio": float(np.exp(np.median(lr))) if n else float("nan"),
           "dominance": paired_dominance(a, b) if n else float("nan")}
    if n < 2:
        out["p"] = float("nan")
    elif np.allclose(lr, 0):
        out["p"] = 1.0
    else:
        out["p"] = float(stats.wilcoxon(lr, zero_method="wilcox", alternative="two-sided").pvalue)
    if groups is not None:
        g = np.asarray(groups)[ok]
        sites = sorted(set(g.tolist()))
        out["wins"] = int(sum(np.median(a[g == s]) < np.median(b[g == s]) for s in sites))
        out["sites"] = len(sites)
    return out
