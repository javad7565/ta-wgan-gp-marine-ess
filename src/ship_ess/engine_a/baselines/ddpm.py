"""1-D denoising diffusion (DDPM) baseline (engine_a Task 2.9).

Each profile is the flattened length-T sequence. A small time-conditioned MLP
predicts the noise added at each diffusion step; we train with the standard DDPM
epsilon-MSE objective on a linear beta schedule and generate by ancestral
sampling. Outputs are clamped to the data's [0, 1] range. Exposes the shared
fit()/sample() interface.

Known defect: with the default 100 steps and a
linear beta schedule up to 0.02, alpha_bar_T ~ exp(-1) ~ 0.37, so the forward
process never reaches N(0, I) while sampling starts from N(0, I). Kept
unchanged only so the earlier tables remain reproducible; new experiments use
``ddpm_unet.DDPMUNet1DBaseline``.
"""
import numpy as np
import torch
import torch.nn as nn

from ship_ess import config
from ship_ess.engine_a.compile_utils import maybe_compile


class _NoisePredictor(nn.Module):
    def __init__(self, dim, n_steps, hidden=256, temb=64):
        super().__init__()
        self.temb = nn.Embedding(n_steps, temb)
        self.net = nn.Sequential(
            nn.Linear(dim + temb, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t):
        h = torch.cat([x, self.temb(t)], dim=1)
        return self.net(h)


class DDPM1DBaseline:
    def __init__(self, n_steps=100, beta_start=1e-4, beta_end=0.02,
                 hidden=256, lr=1e-3, device="cpu", compile=False):
        self.n_steps = n_steps
        self.device = device
        self.dim = config.EA_T
        self.lr = lr
        self.net = _NoisePredictor(self.dim, n_steps, hidden=hidden).to(device)
        maybe_compile(self.net, compile, "ddpm")
        betas = torch.linspace(beta_start, beta_end, n_steps, device=device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.alpha_bar = torch.cumprod(self.alphas, dim=0)

    def fit(self, X, y=None, n_epochs=None, batch=None, seed=None):
        n_epochs = config.EA_N_EPOCHS if n_epochs is None else n_epochs
        batch = config.EA_BATCH if batch is None else batch
        seed = config.SEED if seed is None else seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32,
                             device=self.device).reshape(np.shape(X)[0], -1)
        n = Xt.shape[0]
        history = {"loss": []}

        for _ in range(n_epochs):
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                idx = torch.as_tensor(perm[i:i + batch], device=self.device)
                x0 = Xt[idx]
                b = x0.shape[0]
                t = torch.randint(0, self.n_steps, (b,), device=self.device)
                noise = torch.randn_like(x0)
                ab = self.alpha_bar[t].unsqueeze(1)
                xt = ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise
                pred = self.net(xt, t)
                loss = ((pred - noise) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                history["loss"].append(float(loss.item()))
        return history

    @torch.no_grad()
    def sample(self, n, y=None, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        x = torch.randn(n, self.dim, device=self.device)
        for step in reversed(range(self.n_steps)):
            t = torch.full((n,), step, dtype=torch.long, device=self.device)
            eps = self.net(x, t)
            alpha = self.alphas[step]
            ab = self.alpha_bar[step]
            coef = (1.0 - alpha) / (1.0 - ab).sqrt()
            mean = (x - coef * eps) / alpha.sqrt()
            if step > 0:
                x = mean + self.betas[step].sqrt() * torch.randn_like(x)
            else:
                x = mean
        x = x.clamp(0.0, 1.0)
        return x.reshape(n, config.EA_H, config.EA_W).cpu().numpy()
