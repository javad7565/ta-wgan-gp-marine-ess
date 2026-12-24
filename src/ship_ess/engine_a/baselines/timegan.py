"""TimeGAN baseline (engine_a Task 2.9).

Faithful-but-compact TimeGAN (Yoon et al., 2019) on the length-T profile treated
as a (T, 1) sequence. Five GRU networks — embedder, recovery, generator,
supervisor, discriminator — trained in the canonical three phases:

  1. embedding (autoencoder reconstruction),
  2. supervised (next-step latent prediction),
  3. joint adversarial + supervised + reconstruction.

Generation maps noise -> generator -> supervisor -> recovery. Outputs lie in
[0, 1] (recovery ends in a sigmoid). Shared fit()/sample() interface.
"""
import numpy as np
import torch
import torch.nn as nn

from ship_ess import config
from ship_ess.engine_a.compile_utils import maybe_compile


class _GRUNet(nn.Module):
    """GRU stack + linear head with a configurable output activation."""

    def __init__(self, in_dim, hidden, out_dim, activation="sigmoid"):
        super().__init__()
        self.rnn = nn.GRU(in_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)
        self.act = nn.Sigmoid() if activation == "sigmoid" else nn.Identity()

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.act(self.fc(h))


class TimeGANBaseline:
    def __init__(self, hidden=24, z_dim=24, lr=1e-3, gamma=1.0, device="cpu", compile=False):
        self.hidden = hidden
        self.z_dim = z_dim
        self.lr = lr
        self.gamma = gamma
        self.device = device
        self.seq_len = config.EA_T

        self.embedder = _GRUNet(1, hidden, hidden).to(device)
        self.recovery = _GRUNet(hidden, hidden, 1).to(device)
        self.generator = _GRUNet(z_dim, hidden, hidden).to(device)
        self.supervisor = _GRUNet(hidden, hidden, hidden).to(device)
        self.discriminator = _GRUNet(hidden, hidden, 1, activation="identity").to(device)
        for net_name in ("embedder", "recovery", "generator", "supervisor", "discriminator"):
            maybe_compile(getattr(self, net_name), compile, f"timegan.{net_name}")
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()

    def _params(self, *nets):
        ps = []
        for net in nets:
            ps += list(net.parameters())
        return ps

    def fit(self, X, y=None, n_epochs=None, batch=None, seed=None):
        n_epochs = config.EA_N_EPOCHS if n_epochs is None else n_epochs
        batch = config.EA_BATCH if batch is None else batch
        seed = config.SEED if seed is None else seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32,
                             device=self.device).reshape(np.shape(X)[0], -1, 1)
        n = Xt.shape[0]

        opt_er = torch.optim.Adam(self._params(self.embedder, self.recovery), lr=self.lr)
        opt_s = torch.optim.Adam(self._params(self.supervisor), lr=self.lr)
        opt_g = torch.optim.Adam(self._params(self.generator, self.supervisor), lr=self.lr)
        opt_d = torch.optim.Adam(self._params(self.discriminator), lr=self.lr)

        hist = {"emb": [], "sup": [], "g": [], "d": []}

        def batches():
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                yield Xt[torch.as_tensor(perm[i:i + batch], device=self.device)]

        # Phase 1 — embedding (autoencoder).
        for _ in range(n_epochs):
            for x in batches():
                h = self.embedder(x)
                x_tilde = self.recovery(h)
                loss = self.mse(x_tilde, x)
                opt_er.zero_grad(); loss.backward(); opt_er.step()
                hist["emb"].append(float(loss.item()))

        # Phase 2 — supervised next-step latent prediction.
        for _ in range(n_epochs):
            for x in batches():
                h = self.embedder(x).detach()
                h_sup = self.supervisor(h)
                loss = self.mse(h_sup[:, :-1, :], h[:, 1:, :])
                opt_s.zero_grad(); loss.backward(); opt_s.step()
                hist["sup"].append(float(loss.item()))

        # Phase 3 — joint adversarial + supervised + reconstruction.
        for _ in range(n_epochs):
            for x in batches():
                b = x.shape[0]
                z = torch.randn(b, self.seq_len, self.z_dim, device=self.device)

                # Generator + supervisor update.
                h = self.embedder(x).detach()
                e_hat = self.generator(z)
                h_hat = self.supervisor(e_hat)
                d_fake = self.discriminator(h_hat)
                g_loss_u = self.bce(d_fake, torch.ones_like(d_fake))
                g_loss_s = self.mse(self.supervisor(h)[:, :-1, :], h[:, 1:, :])
                g_loss = g_loss_u + self.gamma * g_loss_s
                opt_g.zero_grad(); g_loss.backward(); opt_g.step()
                hist["g"].append(float(g_loss.item()))

                # Embedding refresh (reconstruction + supervised).
                h = self.embedder(x)
                x_tilde = self.recovery(h)
                e_loss = self.mse(x_tilde, x) \
                    + 0.1 * self.mse(self.supervisor(h)[:, :-1, :], h[:, 1:, :].detach())
                opt_er.zero_grad(); e_loss.backward(); opt_er.step()
                hist["emb"].append(float(e_loss.item()))

                # Discriminator update.
                h = self.embedder(x).detach()
                e_hat = self.generator(z).detach()
                h_hat = self.supervisor(e_hat).detach()
                d_real = self.discriminator(h)
                d_fake = self.discriminator(h_hat)
                d_loss = self.bce(d_real, torch.ones_like(d_real)) \
                    + self.bce(d_fake, torch.zeros_like(d_fake))
                opt_d.zero_grad(); d_loss.backward(); opt_d.step()
                hist["d"].append(float(d_loss.item()))

        return hist

    @torch.no_grad()
    def sample(self, n, y=None, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        z = torch.randn(n, self.seq_len, self.z_dim, device=self.device)
        e_hat = self.generator(z)
        h_hat = self.supervisor(e_hat)
        x_hat = self.recovery(h_hat)                  # (n, T, 1) in [0,1]
        flat = x_hat.squeeze(-1).cpu().numpy()
        return flat.reshape(n, config.EA_H, config.EA_W)
