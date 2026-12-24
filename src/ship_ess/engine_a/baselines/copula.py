"""Gaussian-copula baseline (engine_a Task 2.9).

A classic statistical generator: model the dependence structure with a Gaussian
copula and keep the empirical marginals. Each profile is treated as a length-T
vector; we transform columns to normal scores, fit a (shrinkage-regularized)
correlation matrix, sample from the multivariate normal, and invert through the
empirical quantiles. Pure NumPy/SciPy — no training, deterministic given a seed.
"""
import numpy as np
from scipy.stats import norm

from ship_ess import config


class GaussianCopulaBaseline:
    def __init__(self, shrinkage=0.05):
        # Shrinkage toward the identity keeps the TxT correlation matrix PSD when
        # N << T (few profiles, long sequences).
        self.shrinkage = shrinkage
        self._cols = None      # stored marginals (sorted), per dimension
        self._chol = None      # Cholesky factor of the regularized correlation

    def fit(self, X, y=None):
        self._shape = np.shape(X)[1:]                                 # e.g. (H, W)
        Xt = np.asarray(X, dtype=float).reshape(np.shape(X)[0], -1)   # (N, T)
        n, t = Xt.shape
        self._cols = np.sort(Xt, axis=0)                              # marginals

        # Column-wise normal scores via rank -> uniform -> inverse normal CDF.
        ranks = np.argsort(np.argsort(Xt, axis=0), axis=0) + 1.0
        u = ranks / (n + 1.0)
        z = norm.ppf(u)                                              # (N, T)

        corr = np.corrcoef(z, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        corr = (1.0 - self.shrinkage) * corr + self.shrinkage * np.eye(t)
        self._chol = self._safe_cholesky(corr)
        self._T = t
        return self

    @staticmethod
    def _safe_cholesky(corr):
        jitter = 0.0
        eye = np.eye(corr.shape[0])
        for _ in range(8):
            try:
                return np.linalg.cholesky(corr + jitter * eye)
            except np.linalg.LinAlgError:
                jitter = max(1e-8, jitter * 10)
        # Fall back to an eigenvalue clip if Cholesky keeps failing.
        w, v = np.linalg.eigh(corr)
        w = np.clip(w, 1e-8, None)
        return v @ np.diag(np.sqrt(w))

    def _invert_marginals(self, u):
        # Map uniforms back through each column's empirical quantile function.
        out = np.empty_like(u)
        n = self._cols.shape[0]
        grid = (np.arange(n) + 0.5) / n
        for j in range(u.shape[1]):
            out[:, j] = np.interp(u[:, j], grid, self._cols[:, j])
        return out

    def sample(self, n, y=None, seed=None):
        rng = np.random.default_rng(seed)
        zz = rng.standard_normal((n, self._T)) @ self._chol.T
        u = norm.cdf(zz)
        flat = self._invert_marginals(u)
        return flat.reshape((n,) + tuple(self._shape)).astype(np.float32)
