"""Resampling baselines (Phase 0; baseline B1): what a planner does without
any generative model.

* ``HistoricalSampler`` draws whole training windows (optionally from the
  requested event class). It reproduces history exactly, so it is the bar a
  generator must clear on temporal fidelity; its weakness is that it can only
  repeat the past.
* ``StationaryBootstrap`` (Politis & Romano, 1994) builds new trajectories by
  concatenating blocks of random geometric length (mean ``mean_block`` steps)
  cut from the continuous training series.
"""
import numpy as np


class HistoricalSampler:
    def __init__(self):
        self._X = None
        self._y = None

    def fit(self, X, y=None, **_):
        self._X = np.asarray(X, dtype=np.float32)
        self._y = None if y is None else np.asarray(y)
        return self

    def sample(self, n, y=None, seed=None):
        rng = np.random.default_rng(seed)
        if y is None or self._y is None:
            idx = rng.integers(0, len(self._X), size=n)
        else:
            y = np.asarray(y)
            idx = np.empty(n, dtype=int)
            pool_all = np.arange(len(self._X))
            if y.ndim == 2:
                # label compositions: match whole rows; unseen rows draw from all
                kt, kq = np.round(self._y, 4), np.round(y, 4)
                rows, inv = np.unique(kq, axis=0, return_inverse=True)
                for j, row in enumerate(rows):
                    pool = np.flatnonzero((kt == row).all(axis=1))
                    pool = pool if len(pool) else pool_all
                    sel = np.flatnonzero(inv.ravel() == j)
                    idx[sel] = rng.choice(pool, size=len(sel), replace=True)
                return self._X[idx].copy()
            for c in np.unique(y):
                pool = np.flatnonzero(self._y == c)
                pool = pool if len(pool) else pool_all
                sel = np.flatnonzero(y == c)
                idx[sel] = rng.choice(pool, size=len(sel), replace=True)
        return self._X[idx].copy()


def series_from_windows(X, stride):
    """Rebuild the continuous series behind consecutive windows taken with a
    given stride (windows must be in time order and contiguous)."""
    X = np.asarray(X).reshape(len(X), -1)
    head = [x[:stride] for x in X[:-1]]
    return np.concatenate(head + [X[-1]])


def contiguous_runs(n, t_start=None, stride=None, dt_hours=None):
    """Split window indices 0..n-1 into runs whose starts are exactly one stride
    apart. Without ``t_start`` all windows form one run (legacy behaviour).

    Data v2 drops windows that contain a gap or straddle a split boundary, so
    the training windows are not always contiguous; gluing them into one series
    would create joins that never happened.
    """
    if t_start is None:
        return [np.arange(n)]
    t = np.asarray(t_start).astype("datetime64[m]")
    step = np.timedelta64(int(round(stride * dt_hours * 60)), "m")
    breaks = np.flatnonzero(np.diff(t) != step) + 1
    return np.split(np.arange(n), breaks)


def segments_from_windows(X, stride, t_start=None, dt_hours=None):
    """List of continuous 1-D series, one per contiguous run of windows."""
    X = np.asarray(X).reshape(len(X), -1)
    return [series_from_windows(X[r], stride)
            for r in contiguous_runs(len(X), t_start, stride, dt_hours)]


class StationaryBootstrap:
    """Blocks never cross a segment end: a block that would is cut short and
    the next block starts at a new random position (no wrap-around)."""

    def __init__(self, mean_block=24, stride=None):
        self.mean_block = mean_block
        self.stride = stride
        self._series = None
        self._seg_end = None
        self._shape = None

    def fit(self, X, y=None, stride=None, t_start=None, dt_hours=None, **_):
        X = np.asarray(X, dtype=np.float32)
        self._shape = X.shape[1:]
        stride = stride or self.stride
        if stride is None:
            raise ValueError("StationaryBootstrap needs the window stride")
        segs = segments_from_windows(X, stride, t_start, dt_hours)
        self._series = np.concatenate(segs)
        ends = np.cumsum([len(g) for g in segs])
        self._seg_end = np.repeat(ends, [len(g) for g in segs])   # exclusive end per position
        self.n_segments = len(segs)
        return self

    def sample(self, n, y=None, seed=None):
        rng = np.random.default_rng(seed)
        S = self._series
        T = int(np.prod(self._shape))
        p = 1.0 / self.mean_block
        out = np.empty((n, T), dtype=np.float32)
        for i in range(n):
            k = 0
            while k < T:
                pos = rng.integers(len(S))
                L = min(rng.geometric(p), T - k, int(self._seg_end[pos] - pos))
                out[i, k:k + L] = S[pos:pos + L]
                k += L
        return out.reshape((n,) + tuple(self._shape))
