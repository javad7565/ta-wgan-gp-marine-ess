import torch
import torch.nn as nn

from ship_ess import config
from ship_ess.engine_a.models.attention import SelfAttention2d


class Generator(nn.Module):
    """Conditional generator for the folded WGAN-GP family.

    Layout follows Chen et al. (2018): two fully connected layers, then two
    stride-2 transposed convolutions up to an ``h x w`` image (the folded
    trajectory, ``T = h*w``). LayerNorm in the FC stack, GroupNorm in the conv
    stack (not BatchNorm, which is incompatible with the gradient penalty):

      [z; y] -> FC 1024 -> LN -> ReLU
      [.; y] -> FC base_ch*(h/4)*(w/4) -> LN -> ReLU -> reshape
      concat spatial y -> ConvT(->64, k5 s2) -> GN(8) -> ReLU      (h/2, w/2)
      [optional self-attention on the 64-channel map: attn_at="feature"]
      concat spatial y -> ConvT(->1,  k5 s2)                        (h, w)
      [optional self-attention on the output map: attn_at="output"]
      sigmoid -> (B, 1, h, w) in [0, 1]

    Defaults (``h = w = 24``, attention at the output) reproduce the earlier
    model exactly, including its state-dict keys. Note: attention on
    the 1-channel output map has a rank-1 query/key and does almost nothing;
    the variants either drop it or use ``attn_at="feature"``.
    """

    def __init__(self, dim_z=100, n_events=5, base_ch=128, use_attention=True,
                 h=None, w=None, attn_at="output"):
        super().__init__()
        h = config.EA_H if h is None else int(h)
        w = config.EA_W if w is None else int(w)
        if h % 4 or w % 4:
            raise ValueError(f"fold ({h} x {w}) must have both sides divisible by 4")
        if attn_at not in ("output", "feature"):
            raise ValueError(f"attn_at must be 'output' or 'feature', got {attn_at!r}")
        self.dim_z = dim_z
        self.n_events = n_events
        self.base_ch = base_ch
        self.use_attention = use_attention
        self.attn_at = attn_at
        self.h, self.w = h, w
        self.h4, self.w4 = h // 4, w // 4

        self.fc1 = nn.Linear(dim_z + n_events, 1024)
        self.ln1 = nn.LayerNorm(1024)
        self.fc2 = nn.Linear(1024 + n_events, base_ch * self.h4 * self.w4)
        self.ln2 = nn.LayerNorm(base_ch * self.h4 * self.w4)

        self.deconv1 = nn.ConvTranspose2d(base_ch + n_events, 64,
                                          kernel_size=5, stride=2,
                                          padding=2, output_padding=1)
        self.gn1 = nn.GroupNorm(8, 64)
        self.deconv2 = nn.ConvTranspose2d(64 + n_events, 1,
                                          kernel_size=5, stride=2,
                                          padding=2, output_padding=1)
        use_out = use_attention and attn_at == "output"
        use_feat = use_attention and attn_at == "feature"
        # `attn` keeps its original name so earlier checkpoints still load.
        self.attn = SelfAttention2d(1) if use_out else nn.Identity()
        self.attn_feat = SelfAttention2d(64) if use_feat else nn.Identity()
        self.relu = nn.ReLU()

    def _spatial_label(self, y, h, w):
        B = y.shape[0]
        return y.view(B, self.n_events, 1, 1).expand(B, self.n_events, h, w)

    def forward(self, z, y):
        h = self.relu(self.ln1(self.fc1(torch.cat([z, y], dim=1))))
        h = self.relu(self.ln2(self.fc2(torch.cat([h, y], dim=1))))
        h = h.view(-1, self.base_ch, self.h4, self.w4)
        h = torch.cat([h, self._spatial_label(y, self.h4, self.w4)], dim=1)
        h = self.relu(self.gn1(self.deconv1(h)))            # (B, 64, h/2, w/2)
        h = self.attn_feat(h)
        h = torch.cat([h, self._spatial_label(y, self.h // 2, self.w // 2)], dim=1)
        h = self.deconv2(h)                                  # (B, 1, h, w)
        h = self.attn(h)
        return torch.sigmoid(h)


class Generator1D(nn.Module):
    """Unfolded control generator (Exp 2.5, "is the fold needed at all?").

    The same layout as ``Generator`` with every 2-D operation replaced by its
    1-D counterpart along time: two fully connected layers, then two stride-2
    transposed 1-D convolutions up to the length-``T`` series. The kernel has
    ``kernel`` = 25 taps, as many as the 5 x 5 kernel of the folded generator.
    ``base_ch`` (channels at length T/4) is chosen by ``match_generator_1d`` so
    that the parameter count matches the folded generator within 10%.

      [z; y] -> FC 1024 -> LN -> ReLU
      [.; y] -> FC base_ch*(T/4) -> LN -> ReLU -> reshape (base_ch, T/4)
      concat y -> ConvT1d(->64, k, s2) -> GN(8) -> ReLU          (T/2)
      concat y -> ConvT1d(->1,  k, s2)                            (T)
      sigmoid -> reshape (B, 1, h, w) in [0, 1]

    The output is returned in the folded shape (row-major, the same order as
    the data's folding) only so that it plugs into the existing training and
    sampling code; no operation of this generator sees the fold.
    """

    def __init__(self, dim_z=100, n_events=5, base_ch=35, h=8, w=24, kernel=25):
        super().__init__()
        T = int(h) * int(w)
        if T % 4:
            raise ValueError(f"T = {T} must be divisible by 4")
        if kernel % 2 == 0:
            raise ValueError("kernel must be odd")
        self.dim_z, self.n_events, self.base_ch = dim_z, n_events, base_ch
        self.h, self.w, self.T, self.T4 = int(h), int(w), T, T // 4
        pad = kernel // 2
        self.fc1 = nn.Linear(dim_z + n_events, 1024)
        self.ln1 = nn.LayerNorm(1024)
        self.fc2 = nn.Linear(1024 + n_events, base_ch * self.T4)
        self.ln2 = nn.LayerNorm(base_ch * self.T4)
        self.deconv1 = nn.ConvTranspose1d(base_ch + n_events, 64, kernel_size=kernel, stride=2,
                                          padding=pad, output_padding=1)
        self.gn1 = nn.GroupNorm(8, 64)
        self.deconv2 = nn.ConvTranspose1d(64 + n_events, 1, kernel_size=kernel, stride=2,
                                          padding=pad, output_padding=1)
        self.relu = nn.ReLU()

    def _label(self, y, L):
        return y.view(y.shape[0], self.n_events, 1).expand(-1, self.n_events, L)

    def forward(self, z, y):
        h = self.relu(self.ln1(self.fc1(torch.cat([z, y], dim=1))))
        h = self.relu(self.ln2(self.fc2(torch.cat([h, y], dim=1))))
        h = h.view(-1, self.base_ch, self.T4)
        h = torch.cat([h, self._label(y, self.T4)], dim=1)
        h = self.relu(self.gn1(self.deconv1(h)))              # (B, 64, T/2)
        h = torch.cat([h, self._label(y, self.T // 2)], dim=1)
        h = self.deconv2(h)                                    # (B, 1, T)
        return torch.sigmoid(h).view(-1, 1, self.h, self.w)


def match_generator_1d(h, w, dim_z=100, n_events=5, kernel=25, tol=0.10):
    """``base_ch`` of ``Generator1D`` whose parameter count is closest to the folded
    ``Generator`` (no attention) at the same fold; raises if none is within ``tol``."""
    target = sum(p.numel() for p in Generator(dim_z, n_events, use_attention=False, h=h, w=w).parameters())
    best = None
    for c in range(8, 257):
        n = sum(p.numel() for p in Generator1D(dim_z, n_events, c, h, w, kernel).parameters())
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (c, n)
    if abs(best[1] - target) > tol * target:
        raise ValueError(f"no base_ch within {tol:.0%} of {target} parameters (best {best})")
    return best[0], best[1], target
