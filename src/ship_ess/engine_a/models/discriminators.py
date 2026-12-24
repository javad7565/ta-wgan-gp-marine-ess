import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from ship_ess import config
from ship_ess.engine_a.models.attention import SelfAttention2d


def _maybe_sn(module, use_spectral_norm):
    """Wrap in spectral norm unless ablated."""
    return spectral_norm(module) if use_spectral_norm else module


class SpatialDiscriminator(nn.Module):
    """Conditional *folded* discriminator (no sigmoid): judges the trajectory
    folded into an ``h x w`` image. The name "spatial" is historical (earlier
    version); the axis is folded time, not space. ``FoldedDiscriminator`` is
    the alias.

    Defaults (24 x 24, fc width 1024, attention on) reproduce the earlier model.
    ``fc_width`` lets the capacity control (variant V11) add parameters.
    """

    def __init__(self, n_events=5, use_spectral_norm=True, use_attention=True,
                 h=None, w=None, fc_width=1024):
        super().__init__()
        h = config.EA_H if h is None else int(h)
        w = config.EA_W if w is None else int(w)
        if h % 4 or w % 4:
            raise ValueError(f"fold ({h} x {w}) must have both sides divisible by 4")
        self.n_events = n_events
        self.use_spectral_norm = use_spectral_norm
        self.use_attention = use_attention
        self.h, self.w = h, w
        sn = lambda m: _maybe_sn(m, use_spectral_norm)
        self.conv1 = sn(nn.Conv2d(1 + n_events, 64, 5, stride=2, padding=2))
        self.attn = SelfAttention2d(64) if use_attention else nn.Identity()
        self.conv2 = sn(nn.Conv2d(64 + n_events, 128, 5, stride=2, padding=2))
        self.gn = nn.GroupNorm(8, 128)
        self.fc1 = sn(nn.Linear(128 * (h // 4) * (w // 4) + n_events, fc_width))
        self.ln = nn.LayerNorm(fc_width)
        self.fc2 = sn(nn.Linear(fc_width + n_events, 1))
        self.act = nn.LeakyReLU(0.2)

    def _spatial_label(self, y, h, w):
        B = y.shape[0]
        return y.view(B, self.n_events, 1, 1).expand(B, self.n_events, h, w)

    def forward(self, x, y):
        x = x.view(x.shape[0], 1, self.h, self.w)
        h = torch.cat([x, self._spatial_label(y, self.h, self.w)], dim=1)
        h = self.act(self.conv1(h))                       # (B, 64, h/2, w/2)
        h = self.attn(h)
        h = torch.cat([h, self._spatial_label(y, h.shape[-2], h.shape[-1])], dim=1)
        h = self.act(self.gn(self.conv2(h)))              # (B, 128, h/4, w/4)
        h = torch.flatten(h, 1)
        h = self.act(self.ln(self.fc1(torch.cat([h, y], dim=1))))
        return self.fc2(torch.cat([h, y], dim=1))         # (B, 1), no sigmoid


class TemporalDiscriminator(nn.Module):
    """Unconditional *sequence* discriminator over the unfolded trajectory (no
    sigmoid). ``SequenceDiscriminator`` is the alias.

    A stack of ``n_layers`` stride-2 1-D convolutions (kernel ``kernel``) gives a
    receptive field of ``1 + (kernel-1)*(2**n_layers - 1)`` steps
    (5 -> 13 -> 29 -> 61 -> 125 for kernel 5). ``head="fc"`` (earlier default) ends
    in a linear layer over all positions; ``head="mean"`` averages a per-position
    score instead, so the discriminator only ever judges windows of the
    receptive-field length (used for the receptive-field sweep, H2).

    Defaults (3 layers, kernel 5, fc head) reproduce the earlier model.
    """

    def __init__(self, seq_len=576, use_spectral_norm=True, n_layers=3, kernel=5,
                 head="fc", max_channels=128):
        super().__init__()
        if head not in ("fc", "mean"):
            raise ValueError(f"head must be 'fc' or 'mean', got {head!r}")
        if seq_len % (2 ** n_layers):
            raise ValueError(f"seq_len {seq_len} not divisible by 2**{n_layers}")
        self.seq_len = seq_len
        self.use_spectral_norm = use_spectral_norm
        self.n_layers = n_layers
        self.kernel = kernel
        self.head = head
        sn = lambda m: _maybe_sn(m, use_spectral_norm)
        chans = [1] + [min(32 * 2 ** i, max_channels) for i in range(n_layers)]
        self.chans = chans
        convs = [sn(nn.Conv1d(chans[i], chans[i + 1], kernel, stride=2, padding=kernel // 2))
                 for i in range(n_layers)]
        # conv1/conv2/conv3 attribute names are kept for the earlier checkpoints.
        for i, c in enumerate(convs):
            setattr(self, f"conv{i + 1}", c)
        out_len = seq_len // (2 ** n_layers)
        if head == "fc":
            self.fc = sn(nn.Linear(chans[-1] * out_len, 1))
        else:
            self.fc = sn(nn.Conv1d(chans[-1], 1, 1))
        self.act = nn.LeakyReLU(0.2)

    @property
    def receptive_field(self):
        return 1 + (self.kernel - 1) * (2 ** self.n_layers - 1)

    def _features(self, x):
        B = x.shape[0]
        h = x.reshape(B, 1, -1)                           # (B, 1, T)
        for i in range(self.n_layers):
            h = self.act(getattr(self, f"conv{i + 1}")(h))
        return h

    def forward(self, x):
        h = self._features(x)
        if self.head == "fc":
            return self.fc(torch.flatten(h, 1))           # (B, 1), no sigmoid
        return self.fc(h).mean(dim=2)                     # (B, 1), no sigmoid


# names (paper terminology).
FoldedDiscriminator = SpatialDiscriminator
SequenceDiscriminator = TemporalDiscriminator
