"""Reproducibility helpers for the pipeline (Phase 0.1).

``set_determinism`` seeds every RNG and switches PyTorch to deterministic
kernels, so two runs of the same config and seed give identical numbers on the
same hardware (the main-table and ablation rows of the same config
differed because CUDA kernels were non-deterministic).

``run_metadata`` records what is needed to trace a result back to its code.
"""
import os
import platform
import random
import subprocess
import time

import numpy as np
import torch


def set_determinism(seed, deterministic=True):
    """Seed python/numpy/torch and (optionally) force deterministic kernels.

    ``CUBLAS_WORKSPACE_CONFIG`` must be set before the first cuBLAS call for
    deterministic GEMMs on CUDA >= 10.2; setting it here is harmless when it is
    already set or when running on CPU.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def git_revision(root=None):
    """Short git hash of the working tree, with a '+dirty' suffix if modified.
    Returns 'unknown' outside a git repository."""
    root = root or os.path.dirname(os.path.abspath(__file__))
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_metadata():
    """Environment record stored next to every run's results."""
    return {
        "git": git_revision(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        "device_name": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else platform.processor()),
        "host": platform.node(),
    }


def cuda_blocking_sync(device=0):
    """Make host waits on the GPU sleep instead of spinning (CUDA driver flag
    ``CU_CTX_SCHED_BLOCKING_SYNC``). Must run before the process creates its
    CUDA context. Speed is unchanged for our small-kernel training (measured
    171 vs 173 ms per step under load) while a worker's CPU use drops from a
    full core to ~60 %, which matters with 8 workers on one CPU. Numerics are
    unaffected (scheduling flag only). Returns True if the flag was set."""
    import ctypes
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    if cu.cuInit(0) != 0:
        return False
    dev = ctypes.c_int()
    if cu.cuDeviceGet(ctypes.byref(dev), device) != 0:
        return False
    return cu.cuDevicePrimaryCtxSetFlags_v2(dev, 4) == 0
