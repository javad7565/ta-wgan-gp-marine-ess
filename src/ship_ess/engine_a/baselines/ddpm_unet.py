"""1-D U-Net DDPM baseline with a cosine noise schedule (Phase 0.5; replaces the
earlier ``DDPM1DBaseline`` for new experiments).

Why a new baseline: the earlier DDPM used 100 steps of a linear beta
schedule up to 0.02, so alpha_bar_T ~ exp(-1) ~ 0.37 and the forward process
never reached N(0, I); sampling nevertheless started from N(0, I). Its
denoiser was a 2-layer MLP. This version uses the cosine schedule of Nichol &
Dhariwal (2021) with ``n_steps`` >= 500 (alpha_bar_T < 1e-3 by construction),
a small 1-D U-Net with sinusoidal time embedding and GroupNorm, data scaled to
[-1, 1], epsilon prediction and ancestral sampling. Unconditional.
"""
import math

import numpy as np
import torch
import torch.nn as nn

from ship_ess.engine_a.compile_utils import maybe_compile


def cosine_alpha_bar(n_steps, s=0.008, max_beta=0.999):
    """Betas and alpha_bar of the cosine schedule (Nichol & Dhariwal, 2021)."""
    t = torch.arange(n_steps + 1, dtype=torch.float64) / n_steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = f / f[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=max_beta)
    alphas = 1 - betas
    return betas.float(), torch.cumprod(alphas, 0).float()


def _temb(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class _Block(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.t = nn.Linear(tdim, cout)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x, te):
        h = self.act(self.n1(self.c1(x)))
        h = h + self.t(te)[:, :, None]
        h = self.act(self.n2(self.c2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """Two-level 1-D U-Net; the sequence length must be divisible by 4."""

    def __init__(self, ch=32, tdim=64):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv1d(1, ch, 3, padding=1)
        self.d1 = _Block(ch, ch, tdim)
        self.down1 = nn.Conv1d(ch, 2 * ch, 4, stride=2, padding=1)
        self.d2 = _Block(2 * ch, 2 * ch, tdim)
        self.down2 = nn.Conv1d(2 * ch, 4 * ch, 4, stride=2, padding=1)
        self.mid = _Block(4 * ch, 4 * ch, tdim)
        self.up2 = nn.ConvTranspose1d(4 * ch, 2 * ch, 4, stride=2, padding=1)
        self.u2 = _Block(4 * ch, 2 * ch, tdim)
        self.up1 = nn.ConvTranspose1d(2 * ch, ch, 4, stride=2, padding=1)
        self.u1 = _Block(2 * ch, ch, tdim)
        self.out = nn.Conv1d(ch, 1, 3, padding=1)

    def forward(self, x, t):
        te = self.tmlp(_temb(t, self.tdim))
        h0 = self.d1(self.inp(x), te)
        h1 = self.d2(self.down1(h0), te)
        h = self.mid(self.down2(h1), te)
        h = self.u2(torch.cat([self.up2(h), h1], 1), te)
        h = self.u1(torch.cat([self.up1(h), h0], 1), te)
        return self.out(h)


class DDPMUNet1DBaseline:
    def __init__(self, seq_len, h=None, w=None, n_steps=500, ch=32, lr=2e-4,
                 device="cpu", compile=False):
        if seq_len % 4:
            raise ValueError("seq_len must be divisible by 4")
        self.seq_len, self.h, self.w = seq_len, h, w
        self.n_steps, self.lr, self.device = n_steps, lr, device
        self.net = UNet1D(ch=ch).to(device)
        maybe_compile(self.net, compile, "ddpm_unet")
        betas, ab = cosine_alpha_bar(n_steps)
        self.betas, self.alpha_bar = betas.to(device), ab.to(device)
        self.alphas = 1 - self.betas

    def fit(self, X, y=None, n_epochs=100, batch=64, seed=0):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        Xt = torch.as_tensor(np.asarray(X, np.float32).reshape(len(X), 1, -1),
                             device=self.device) * 2 - 1
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        hist = {"loss": []}
        for _ in range(n_epochs):
            perm = rng.permutation(len(Xt))
            for i in range(0, len(Xt), batch):
                x0 = Xt[torch.as_tensor(perm[i:i + batch], device=self.device)]
                t = torch.randint(0, self.n_steps, (len(x0),), device=self.device)
                noise = torch.randn_like(x0)
                ab = self.alpha_bar[t][:, None, None]
                xt = ab.sqrt() * x0 + (1 - ab).sqrt() * noise
                loss = ((self.net(xt, t) - noise) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                hist["loss"].append(float(loss.item()))
        return hist

    @torch.no_grad()
    def sample(self, n, y=None, seed=None, batch=512):
        if seed is not None:
            torch.manual_seed(seed)
        outs = []
        for i in range(0, n, batch):
            m = min(batch, n - i)
            x = torch.randn(m, 1, self.seq_len, device=self.device)
            for step in reversed(range(self.n_steps)):
                t = torch.full((m,), step, dtype=torch.long, device=self.device)
                eps = self.net(x, t)
                a, ab = self.alphas[step], self.alpha_bar[step]
                mean = (x - (1 - a) / (1 - ab).sqrt() * eps) / a.sqrt()
                x = mean + self.betas[step].sqrt() * torch.randn_like(x) if step > 0 else mean
            outs.append(((x + 1) / 2).clamp(0, 1).cpu().numpy())
        out = np.concatenate(outs).reshape(n, -1)
        if self.h is not None and self.w is not None:
            out = out.reshape(n, self.h, self.w)
        return out
