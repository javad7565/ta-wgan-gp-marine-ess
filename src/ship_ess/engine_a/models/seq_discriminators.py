"""Sequence-domain discriminators for the substitution study (Phase 3, H3).

Every class takes the generated or real trajectory as ``(B, 1, H, W)`` or
``(B, T)`` and returns an unbounded Wasserstein score ``(B, 1)`` (no sigmoid).
None uses batch statistics, so all are compatible with the per-sample gradient
penalty, which needs a double backward pass through the discriminator:

* GRU: cuDNN RNN kernels do not support double backward, so the forward pass
  runs with cuDNN disabled (native kernel).
* Transformer: the fused flash / memory-efficient attention kernels do not
  support double backward either, so attention runs on the math kernel.

``build_seq_discriminator`` is the single factory used by the GAN, and
``match_width`` picks the width that brings a substitute's parameter count
within a tolerance of a target (the 1-D CNN's count), so that the comparison
is not a capacity comparison.
"""
import torch
import torch.nn as nn

from ship_ess.engine_a.models.discriminators import TemporalDiscriminator


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def _flat(x):
    return x.reshape(x.shape[0], 1, -1)                  # (B, 1, T)


def _math_attention():
    """Context manager forcing the math SDPA kernel (double-backward safe)."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel   # torch >= 2.3
        return sdpa_kernel(SDPBackend.MATH)
    except ImportError:                                           # torch 2.0-2.2
        return torch.backends.cuda.sdp_kernel(enable_flash=False,
                                              enable_mem_efficient=False,
                                              enable_math=True)


class ConditionalSequenceCNN(TemporalDiscriminator):
    """1-D CNN sequence discriminator that also sees the event label (variant
    V6), broadcast as extra input channels. Tests whether the earlier choice of an
    *unconditional* sequence discriminator matters."""

    def __init__(self, seq_len, n_events=5, **kw):
        super().__init__(seq_len, **kw)
        self.n_events = n_events
        k = self.kernel
        first = nn.Conv1d(1 + n_events, self.chans[1], k, stride=2, padding=k // 2)
        self.conv1 = first

    def forward(self, x, y):
        h = _flat(x)
        lab = y.view(y.shape[0], self.n_events, 1).expand(-1, -1, h.shape[-1])
        h = torch.cat([h, lab], dim=1)
        for i in range(self.n_layers):
            h = self.act(getattr(self, f"conv{i + 1}")(h))
        if self.head == "fc":
            return self.fc(torch.flatten(h, 1))
        return self.fc(h).mean(dim=2)


def dilated_conv1d(conv, x):
    """``conv(x)`` for a 'same'-padded dilated ``nn.Conv1d``, computed as an
    undilated convolution on the ``d`` interleaved phases of ``x`` (identical
    output). With deterministic GPU kernels, the double backward pass of a
    dilated convolution falls back to a kernel ~25x slower; this form keeps
    the fast deterministic kernels. Needs ``T % d == 0``, else falls back."""
    d = conv.dilation[0]
    k = conv.kernel_size[0]
    B, C, T = x.shape
    if d == 1 or T % d or conv.padding[0] != d * (k - 1) // 2 or k % 2 == 0:
        return conv(x)
    xp = x.reshape(B, C, T // d, d).permute(0, 3, 1, 2).reshape(B * d, C, T // d)
    y = nn.functional.conv1d(xp, conv.weight, conv.bias, padding=(k - 1) // 2)
    return y.reshape(B, d, -1, T // d).permute(0, 2, 3, 1).reshape(B, -1, T)


class TCNDiscriminator(nn.Module):
    """Dilated temporal convolutional network (Bai et al., 2018): stride-1
    residual blocks with dilations 1, 2, 4, ..., then a mean over time."""

    def __init__(self, seq_len, width=32, n_blocks=5, kernel=3):
        super().__init__()
        self.seq_len = seq_len
        self.inp = nn.Conv1d(1, width, 1)
        self.blocks = nn.ModuleList()
        for i in range(n_blocks):
            d = 2 ** i
            self.blocks.append(nn.Sequential(
                nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel - 1) // 2),
                nn.LeakyReLU(0.2),
                nn.Conv1d(width, width, kernel, dilation=d, padding=d * (kernel - 1) // 2),
            ))
        self.act = nn.LeakyReLU(0.2)
        self.out = nn.Linear(width, 1)
        self.receptive_field = 1 + 2 * (kernel - 1) * (2 ** n_blocks - 1)

    def forward(self, x):
        h = self.inp(_flat(x))
        for blk in self.blocks:
            c1, act, c2 = blk
            h = self.act(h + dilated_conv1d(c2, act(dilated_conv1d(c1, h))))
        return self.out(h.mean(dim=2))


class GRUDiscriminator(nn.Module):
    """Single-layer GRU over the sequence; the last hidden state is scored.

    With ``n_tokens`` the trajectory is cut into that many consecutive patches
    and each patch (its ``T / n_tokens`` values) is one GRU input. Under the
    gradient penalty the GRU cannot use cuDNN (no double backward), and the
    native kernel steps through time one input at a time: 192 hourly steps
    cost ~1.5 s per training step on an RTX 3090, 24 patches ~8x less.
    """

    def __init__(self, seq_len, width=64, num_layers=1, n_tokens=None):
        super().__init__()
        self.seq_len = seq_len
        if n_tokens is not None and seq_len % n_tokens:
            raise ValueError(f"seq_len {seq_len} is not a multiple of n_tokens {n_tokens}")
        self.n_tokens = n_tokens
        self.patch = 1 if n_tokens is None else seq_len // n_tokens
        self.gru = nn.GRU(self.patch, width, num_layers=num_layers, batch_first=True)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        B = x.shape[0]
        h = _flat(x).reshape(B, -1, self.patch)          # (B, T / patch, patch)
        with torch.backends.cudnn.flags(enabled=False):
            out, _ = self.gru(h)
        return self.out(out[:, -1])


class TransformerDiscriminator(nn.Module):
    """Small Transformer encoder on non-overlapping patches of the sequence
    (patch length ``patch``), learned positional embedding, mean pooling."""

    def __init__(self, seq_len, width=32, n_layers=2, n_heads=4, patch=8):
        super().__init__()
        if seq_len % patch:
            raise ValueError(f"seq_len {seq_len} not divisible by patch {patch}")
        self.seq_len, self.patch = seq_len, patch
        n_tok = seq_len // patch
        self.embed = nn.Linear(patch, width)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, width))
        layer = nn.TransformerEncoderLayer(width, n_heads, dim_feedforward=2 * width,
                                           dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(width, 1)

    def forward(self, x):
        B = x.shape[0]
        tok = x.reshape(B, self.seq_len // self.patch, self.patch)
        h = self.embed(tok) + self.pos
        with _math_attention():
            h = self.enc(h)
        return self.out(h.mean(dim=1))


class SpectralDiscriminator(nn.Module):
    """Scores the log power spectrum of the (mean-removed) sequence with an MLP;
    a frequency-domain substitute in the spirit of Schwarz et al. (2021)."""

    def __init__(self, seq_len, width=64, eps=1e-6):
        super().__init__()
        self.seq_len, self.eps = seq_len, eps
        n_freq = seq_len // 2                             # drop the DC bin
        self.mlp = nn.Sequential(
            nn.Linear(n_freq, width), nn.LeakyReLU(0.2),
            nn.Linear(width, width), nn.LeakyReLU(0.2),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        s = x.reshape(x.shape[0], -1)
        s = s - s.mean(dim=1, keepdim=True)
        spec = torch.fft.rfft(s, dim=1)
        logp = torch.log(spec.real ** 2 + spec.imag ** 2 + self.eps)[:, 1:]
        return self.mlp(logp)


SEQ_KINDS = ("cnn", "cnn_cond", "tcn", "gru", "transformer", "spectral")


def build_seq_discriminator(kind, seq_len, n_events=5, width=None,
                            use_spectral_norm=False, **kw):
    """Factory for every sequence discriminator. ``width`` is the capacity knob
    used by ``match_width`` (ignored for the 1-D CNN, whose layout is fixed)."""
    if kind == "cnn":
        return TemporalDiscriminator(seq_len, use_spectral_norm=use_spectral_norm, **kw)
    if kind == "cnn_cond":
        return ConditionalSequenceCNN(seq_len, n_events=n_events,
                                      use_spectral_norm=use_spectral_norm, **kw)
    kw = dict(kw)
    if width is not None:
        kw["width"] = width
    if kind == "tcn":
        return TCNDiscriminator(seq_len, **kw)
    if kind == "gru":
        return GRUDiscriminator(seq_len, **kw)
    if kind == "transformer":
        return TransformerDiscriminator(seq_len, **kw)
    if kind == "spectral":
        return SpectralDiscriminator(seq_len, **kw)
    raise ValueError(f"unknown sequence discriminator {kind!r}; choose from {SEQ_KINDS}")


def match_width(kind, seq_len, target, tol=0.10, widths=None, **kw):
    """Width for ``kind`` whose parameter count is closest to ``target``,
    required to be within ``tol`` (relative). Scans widths upward and stops once
    the count passes ``target*(1+tol)``. Returns ``(width, n_params)``."""
    if widths is None:
        step = 4 if kind == "transformer" else 1
        widths = range(step, 1025, step)
    best = None
    for w_ in widths:
        n = count_params(build_seq_discriminator(kind, seq_len, width=w_, **kw))
        err = abs(n - target) / target
        if best is None or err < best[2]:
            best = (w_, n, err)
        if n > target * (1 + tol):
            break
    if best is None or best[2] > tol:
        raise ValueError(f"{kind}: no width within {tol:.0%} of {target} params "
                         f"(best {best[1] if best else None} at width {best[0] if best else None})")
    return best[0], best[1]
