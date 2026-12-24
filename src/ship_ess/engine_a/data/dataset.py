import numpy as np
from ship_ess import config
from ship_ess.engine_a.data.power_curve import power_from_speed


def label_window(profile_norm, low_thr=0.15, std_thr=0.20, trend_thr=0.15):
    """Classify a normalized 1-D power profile into one of 5 event classes.

    0 = steady, 1 = positive ramp, 2 = negative ramp,
    3 = high variability, 4 = low generation.

    Rules (checked in this order) on the normalized profile in [0,1]:
      mean < low_thr                  -> 4 (low generation)
      std  > std_thr                  -> 3 (high variability)
      (last - first) >  trend_thr     -> 1 (positive ramp)
      (last - first) < -trend_thr     -> 2 (negative ramp)
      otherwise                       -> 0 (steady)
    """
    p = np.asarray(profile_norm, dtype=float).ravel()
    mean = p.mean()
    std = p.std()
    trend = p[-1] - p[0]
    if mean < low_thr:
        return 4
    if std > std_thr:
        return 3
    if trend > trend_thr:
        return 1
    if trend < -trend_thr:
        return 2
    return 0


LABEL_BLOCK_HOURS = 48.0


def label_blocks(profile_norm, block_steps):
    """Event label of each consecutive ``block_steps`` block of a profile.

    The rules of :func:`label_window` were set for 48-h windows (earlier model). Applied
    to a whole 8- or 24-day window they almost always return "high
    variability" in the North Sea, so longer windows are labeled per 48-h block
    instead and keep the original meaning of each class.
    """
    p = np.asarray(profile_norm, dtype=float).ravel()
    if block_steps <= 0 or len(p) % block_steps:
        raise ValueError(f"window of {len(p)} steps is not a multiple of {block_steps}")
    return np.array([label_window(b) for b in p.reshape(-1, block_steps)], dtype=np.int64)


def label_composition(blocks, n_events=None):
    """Fraction of blocks in each class, shape (n_events,). For a single block
    this is the one-hot label, so 48-h settings condition exactly as before."""
    n_events = config.EA_N_EVENTS if n_events is None else n_events
    b = np.asarray(blocks, dtype=np.int64).ravel()
    return (np.bincount(b, minlength=n_events) / len(b)).astype(np.float32)


def block_steps_for(dt_hours, block_hours=LABEL_BLOCK_HOURS):
    """Steps per label block; a window shorter than one block is one block."""
    return int(round(block_hours / dt_hours))


def composition_fn(block_steps, n_events=None):
    """Profile -> label composition, used to re-label generated windows."""
    def f(profile):
        p = np.asarray(profile).ravel()
        bs = min(block_steps, len(p))
        return label_composition(label_blocks(p, bs), n_events)
    return f


def split_by_boundaries(starts, window, b_val, b_test):
    """Leak-free three-way temporal split (Phase 0.4).

    ``starts`` are window start positions (in samples) on one continuous
    series; ``b_val`` / ``b_test`` are the first sample of the validation and
    test periods. A window goes to a block only if *all* its samples lie in that
    block; windows that straddle a boundary are dropped, so no two blocks share
    a time step. Returns ``(idx_train, idx_val, idx_test)``.
    """
    starts = np.asarray(starts)
    ends = starts + window                                   # exclusive
    idx_train = np.flatnonzero(ends <= b_val)
    idx_val = np.flatnonzero((starts >= b_val) & (ends <= b_test))
    idx_test = np.flatnonzero(starts >= b_test)
    return idx_train, idx_val, idx_test


def temporal_three_way_split(n, window, stride, n_val, n_test):
    """Three temporal blocks by window counts: the last ``n_test`` windows are
    the test block, the ``n_val`` before them the validation block, and the
    rest the training block, with ``ceil(window/stride) - 1`` overlapping
    windows dropped at each boundary."""
    gap = max(0, int(np.ceil(window / stride)) - 1)
    order = np.arange(n)
    idx_test = order[n - n_test:]
    end_val = n - n_test - gap
    idx_val = order[max(0, end_val - n_val):end_val]
    end_train = max(0, end_val - n_val - gap)
    idx_train = order[:end_train]
    if len(idx_train) == 0 or len(idx_val) == 0:
        raise ValueError("series too short for the requested validation/test sizes")
    return idx_train, idx_val, idx_test


def build_dataset(speed_series, rated_kw, window=None, stride=None,
                  val_frac=0.2, seed=None, split="random", h=None, w=None,
                  test_frac=None, b_val=None, b_test=None):
    """Build a GAN training dataset from a wind-speed time series.

    Steps: speed -> power (power_from_speed) -> normalize by rated_kw, clip [0,1]
    -> slide non-overlapping (default) windows of length `window` -> reshape each
    to (H, W) -> label each window -> shuffle + split train/val.

    Defaults pulled from config: window=EA_T, H=EA_H, W=EA_W, seed=SEED.
    `window` must equal H*W.

    Returns a dict:
      {
        "X": float32 array (N, H, W) in [0,1],
        "y": int array (N,) in 0..4,
        "idx_train": int array, "idx_val": int array,   # disjoint, union == range(N)
        "rated_kw": float,
        "window": int,
      }
    """
    H = config.EA_H if h is None else int(h)
    W = config.EA_W if w is None else int(w)
    if window is None:
        window = H * W
    if seed is None:
        seed = config.SEED
    if stride is None:
        stride = window
    if window != H * W:
        raise ValueError(f"window ({window}) must equal H*W ({H*W})")

    speed = np.asarray(speed_series, dtype=float).ravel()
    power = power_from_speed(speed, rated_kw)
    norm = np.clip(power / rated_kw, 0.0, 1.0)

    starts = range(0, len(norm) - window + 1, stride)
    profiles = [norm[s:s + window] for s in starts]
    if not profiles:
        raise ValueError("series too short for even one window")
    Xflat = np.stack(profiles).astype(np.float32)          # (N, window)
    y = np.array([label_window(p) for p in Xflat], dtype=int)
    X = Xflat.reshape(-1, H, W)                              # (N, H, W)

    n = X.shape[0]
    n_val = max(1, int(round(val_frac * n)))
    if split == "temporal":
        # Leak-free block split: earliest windows -> train, latest -> val, with a
        # gap of overlapping windows dropped so no train window shares timesteps
        # with any val window (avoids temporal leakage).
        order = np.arange(n)
        idx_val = order[n - n_val:]
        gap = max(0, int(np.ceil(window / stride)) - 1)
        idx_train = order[: max(1, n - n_val - gap)]
    elif split == "temporal3":
        # Phase 0.4: train / validation / test blocks with gaps.
        tf = 0.2 if test_frac is None else test_frac
        n_test = max(1, int(round(tf * n)))
        idx_train, idx_val, idx_test = temporal_three_way_split(
            n, window, stride, n_val, n_test)
    elif split == "boundaries":
        if b_val is None or b_test is None:
            raise ValueError("split='boundaries' needs b_val and b_test (sample indices)")
        starts = np.asarray(list(range(0, len(norm) - window + 1, stride)))
        idx_train, idx_val, idx_test = split_by_boundaries(starts, window, b_val, b_test)
    elif split == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        idx_val = np.sort(perm[:n_val])
        idx_train = np.sort(perm[n_val:])
    else:
        raise ValueError(f"unknown split {split!r} (use 'random', 'temporal', "
                         "'temporal3' or 'boundaries')")
    out = {
        "X": X, "y": y,
        "idx_train": idx_train, "idx_val": idx_val,
        "rated_kw": float(rated_kw), "window": int(window),
    }
    if split in ("temporal3", "boundaries"):
        out["idx_test"] = idx_test
    return out
