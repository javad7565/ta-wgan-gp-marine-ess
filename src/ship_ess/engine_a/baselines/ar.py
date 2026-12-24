"""Baseline B3: seasonal autoregression on normal-score (probit) power.

The classical temporal model a power-systems reader expects (
B3: "AR/SARIMA on probit-transformed power + diurnal term"):

1. ``z = Phi^{-1}(F(x))`` with ``F`` the empirical CDF of the training power
   (mid-ranks for ties, so the point masses at 0 and 1 map to single values and
   come back exactly on inversion);
2. remove an hour-of-day mean ``mu[k]`` (windows start at 00:00 UTC);
3. fit an AR model on the deseasonalized scores with lags ``1..p`` plus the
   one-day seasonal lag ``s`` (a seasonal-AR, i.e. SARIMA(p,0,0)x(1,0,0)_s
   without the cross terms), ``p`` chosen by BIC, by least squares over rows
   whose lags stay inside one contiguous segment;
4. sample by simulating the AR from a burn-in of whole days, add ``mu`` back,
   map through ``Phi`` and the empirical quantile function.

Unconditional (ignores event labels), like the copula and the bootstrap.
"""
import numpy as np
from scipy.stats import norm

from ship_ess.engine_a.baselines.bootstrap import segments_from_windows

DEFAULT_P_GRID = (1, 2, 3, 4, 6, 8, 12, 24)


def normal_scores(x, sorted_ref):
    """Mid-rank empirical CDF of ``x`` against ``sorted_ref`` -> standard normal."""
    n = len(sorted_ref)
    lo = np.searchsorted(sorted_ref, x, side="left")
    hi = np.searchsorted(sorted_ref, x, side="right")
    u = np.clip((lo + hi) / (2.0 * n), 0.5 / n, 1 - 0.5 / n)
    return norm.ppf(u)


def _design(segs, lags):
    """Gram matrix X'X, X'y, y'y and row count for the lagged regression.

    Built from dot products, so memory stays O(series) even for 5-min data.
    """
    m = max(lags)
    k = len(lags)
    G = np.zeros((k, k))
    b = np.zeros(k)
    yy, n = 0.0, 0
    for z in segs:
        if len(z) <= m:
            continue
        y = z[m:]
        cols = [z[m - L: len(z) - L] for L in lags]
        for i in range(k):
            b[i] += cols[i] @ y
            for j in range(i, k):
                G[i, j] += cols[i] @ cols[j]
        yy += y @ y
        n += len(y)
    G = G + np.triu(G, 1).T
    return G, b, yy, n


def _companion_radius(coef, lags):
    m = max(lags)
    phi = np.zeros(m)
    for c, L in zip(coef, lags):
        phi[L - 1] = c
    C = np.zeros((m, m))
    C[0] = phi
    C[1:, :-1] = np.eye(m - 1)
    return float(np.max(np.abs(np.linalg.eigvals(C))))


class ARProbitBaseline:
    def __init__(self, dt_hours, stride, p_grid=DEFAULT_P_GRID, seasonal=True):
        self.dt_hours = float(dt_hours)
        self.stride = int(stride)
        self.s = int(round(24.0 / self.dt_hours))          # steps per day
        self.p_grid = tuple(p_grid)
        self.seasonal = seasonal

    def _lags(self, p):
        lags = list(range(1, p + 1))
        if self.seasonal and self.s > p:
            lags.append(self.s)
        return lags

    def fit(self, X, y=None, t_start=None, **_):
        X = np.asarray(X, dtype=float)
        self._shape = X.shape[1:]
        segs = segments_from_windows(X, self.stride, t_start, self.dt_hours)
        allx = np.concatenate(segs)
        self._sorted = np.sort(allx)
        zs = [normal_scores(g, self._sorted) for g in segs]
        # Segments begin at a window start, i.e. 00:00 UTC (phase 0).
        ph = [np.arange(len(g)) % self.s for g in segs]
        zc, pc = np.concatenate(zs), np.concatenate(ph)
        self.mu = np.array([zc[pc == k].mean() if np.any(pc == k) else 0.0
                            for k in range(self.s)])
        zd = [z - self.mu[p] for z, p in zip(zs, ph)]

        best = None
        for p in self.p_grid:
            if p >= self.s and self.seasonal and p != self.s:
                continue
            lags = self._lags(p)
            G, b, yy, n = _design(zd, lags)
            if n <= len(lags) + 1:
                continue
            coef = np.linalg.solve(G + 1e-9 * np.eye(len(lags)), b)
            rss = max(yy - 2 * coef @ b + coef @ G @ coef, 1e-12)
            bic = n * np.log(rss / n) + len(lags) * np.log(n)
            if _companion_radius(coef, lags) >= 0.999:
                continue
            if best is None or bic < best[0]:
                best = (bic, p, lags, coef, rss / n)
        if best is None:
            raise RuntimeError("no stable AR order found")
        _, self.p, self.lags, self.coef, self.sigma2 = best
        self.n_segments = len(segs)
        return self

    def sample(self, n, y=None, seed=None):
        rng = np.random.default_rng(seed)
        T = int(np.prod(self._shape))
        m = max(self.lags)
        burn_days = max(3, int(np.ceil(10 * m / self.s)))
        burn = burn_days * self.s                          # ends at phase 0
        L = burn + T
        z = np.zeros((n, L + m))
        eps = rng.standard_normal((n, L)) * np.sqrt(self.sigma2)
        lag_idx = np.array(self.lags)
        for t in range(L):
            tt = t + m
            z[:, tt] = z[:, tt - lag_idx] @ self.coef + eps[:, t]
        zd = z[:, m + burn:]
        zz = zd + self.mu[np.arange(T) % self.s]
        u = norm.cdf(zz)
        N = len(self._sorted)
        grid = (np.arange(N) + 0.5) / N
        out = np.interp(u, grid, self._sorted)
        return out.reshape((n,) + tuple(self._shape)).astype(np.float32)
