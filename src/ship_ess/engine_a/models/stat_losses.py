"""Differentiable statistic-matching losses (non-adversarial substitutes,
variants V7-V10 of the substitution study).

Each loss compares a generated minibatch ``fake`` with a real minibatch
``real`` (any shape ``(B, ...)``; trailing dims are flattened to time) and is
differentiable with respect to ``fake``. The real-side statistic is detached.

* ``acf_loss``   squared error between batch-mean autocorrelation curves
                 (Eq. 5 of the paper).
* ``psd_loss``   mean |log PSD difference| over a frequency set (Eq. 6),
                 in the spirit of the spectral loss of Durall et al. (2020).
* ``ramp_loss``  1-Wasserstein distance between increment distributions at
                 several horizons (Eq. 7), computed on a common quantile grid
                 so batch sizes may differ.
"""
import torch


def _flat(x):
    return x.reshape(x.shape[0], -1)


def batch_acf(x, lags):
    """Batch-mean biased autocorrelation at the given positive lags (steps)."""
    x = _flat(x)
    x = x - x.mean(dim=1, keepdim=True)
    denom = (x * x).sum(dim=1) + 1e-8
    T = x.shape[1]
    vals = [((x[:, : T - k] * x[:, k:]).sum(dim=1) / denom).mean() for k in lags]
    return torch.stack(vals)


def acf_loss(fake, real, lags):
    return ((batch_acf(fake, lags) - batch_acf(real, lags).detach()) ** 2).sum()


def batch_log_psd(x, eps=1e-6):
    """Batch-mean log power spectrum of mean-removed sequences, DC bin dropped."""
    x = _flat(x)
    x = x - x.mean(dim=1, keepdim=True)
    spec = torch.fft.rfft(x, dim=1)
    power = (spec.real ** 2 + spec.imag ** 2).mean(dim=0)
    return torch.log(power + eps)[1:]


def psd_loss(fake, real, freq_mask=None, eps=1e-6):
    """``freq_mask``: optional boolean tensor over the non-DC rfft bins, e.g. to
    restrict the loss to frequencies below the source data's Nyquist."""
    d = (batch_log_psd(fake, eps) - batch_log_psd(real, eps).detach()).abs()
    if freq_mask is not None:
        d = d[freq_mask]
    return d.mean()


def _quantiles(v, n_q):
    q = torch.linspace(0.0, 1.0, n_q, device=v.device, dtype=v.dtype)
    return torch.quantile(v, q)


def ramp_loss(fake, real, horizons, n_q=256):
    """Sum over horizons (in steps) of the W1 distance between increment
    distributions, approximated on ``n_q`` quantiles."""
    f, r = _flat(fake), _flat(real)
    total = f.new_zeros(())
    for h in horizons:
        df = (f[:, h:] - f[:, :-h]).reshape(-1)
        dr = (r[:, h:] - r[:, :-h]).reshape(-1).detach()
        total = total + (_quantiles(df, n_q) - _quantiles(dr, n_q)).abs().mean()
    return total


def stat_loss(fake, real, which, cfg):
    """Weighted sum of the selected statistic losses.

    ``which``: dict name -> weight, names in {"acf", "psd", "ramp"}.
    ``cfg``  : dict with ``acf_lags``, ``ramp_horizons`` (both in steps) and an
               optional ``psd_mask``.
    """
    total = fake.new_zeros(())
    for name, w in which.items():
        if name == "acf":
            total = total + w * acf_loss(fake, real, cfg["acf_lags"])
        elif name == "psd":
            total = total + w * psd_loss(fake, real, cfg.get("psd_mask"))
        elif name == "ramp":
            total = total + w * ramp_loss(fake, real, cfg["ramp_horizons"])
        else:
            raise ValueError(f"unknown statistic loss {name!r}")
    return total
