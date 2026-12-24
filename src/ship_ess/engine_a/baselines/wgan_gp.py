"""Single-discriminator WGAN-GP baseline (engine_a Task 2.9).

The ablation reference for the full TA-WGAN-GP: same conditional generator and
spatial critic, gradient penalty, n_critic schedule — but **no temporal
discriminator**. If the full model's temporal critic earns its keep, it must beat
this baseline on the temporal metrics. Exposes the common ``fit`` / ``sample``
interface shared by all baselines.

Known confound: this loop trains without the
cosine learning-rate schedule that the full model uses, so the earlier main-table
comparison differed in more than the temporal critic. Kept unchanged so the
earlier tables remain reproducible; new experiments train the single-discriminator
reference with the shared trainer (``experiment_v2``, variant V0).
"""
import numpy as np
import torch
from torch import optim

from ship_ess import config
from ship_ess.engine_a.compile_utils import maybe_compile
from ship_ess.engine_a.models.generator import Generator
from ship_ess.engine_a.models.discriminators import SpatialDiscriminator
from ship_ess.engine_a.models.gan import gradient_penalty


class WGANGPBaseline:
    def __init__(self, dim_z=None, n_events=None, lambda_gp=None,
                 lr=None, beta1=None, beta2=None, device="cpu", compile=False):
        self.dim_z = config.EA_DIM_Z if dim_z is None else dim_z
        self.n_events = config.EA_N_EVENTS if n_events is None else n_events
        self.lambda_gp = config.EA_LAMBDA_GP if lambda_gp is None else lambda_gp
        self.lr = config.EA_LR if lr is None else lr
        self.beta1 = config.EA_BETA1 if beta1 is None else beta1
        self.beta2 = config.EA_BETA2 if beta2 is None else beta2
        self.device = device
        self.G = Generator(self.dim_z, self.n_events).to(device)
        # only G is compiled: the critic runs the gradient penalty (double backward)
        maybe_compile(self.G, compile, "generator")
        # SN-free spatial critic, matching the proposed TA-WGAN-GP so the only
        # difference between this single-D baseline and the full model is the
        # temporal critic (a fair isolation of the temporal critic's effect).
        self.D = SpatialDiscriminator(self.n_events, use_spectral_norm=False).to(device)
        self._eye = torch.eye(self.n_events, device=device)

    def _onehot(self, y):
        return self._eye[torch.as_tensor(y, dtype=torch.long, device=self.device)]

    def fit(self, X, y, n_epochs=None, batch=None, n_critic=None, seed=None):
        n_epochs = config.EA_N_EPOCHS if n_epochs is None else n_epochs
        batch = config.EA_BATCH if batch is None else batch
        n_critic = config.EA_N_CRITIC if n_critic is None else n_critic
        seed = config.SEED if seed is None else seed
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        opt_g = optim.Adam(self.G.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))
        opt_d = optim.Adam(self.D.parameters(), lr=self.lr, betas=(self.beta1, self.beta2))

        Xt = torch.as_tensor(np.asarray(X), dtype=torch.float32,
                             device=self.device).unsqueeze(1)
        yi = torch.as_tensor(np.asarray(y), dtype=torch.long, device=self.device)
        n = Xt.shape[0]
        history = {"loss_d": [], "loss_g": []}

        for _ in range(n_epochs):
            perm = rng.permutation(n)
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                real = Xt[idx]
                yb = self._eye[yi[idx]]
                b = real.shape[0]

                ld = np.nan
                for _ in range(n_critic):
                    opt_d.zero_grad()
                    z = torch.randn(b, self.dim_z, device=self.device)
                    fake = self.G(z, yb).detach()
                    loss_d = (self.D(fake, yb).mean() - self.D(real, yb).mean()
                              + self.lambda_gp * gradient_penalty(self.D, real, fake, yb))
                    loss_d.backward()
                    opt_d.step()
                    ld = loss_d.item()

                opt_g.zero_grad()
                z = torch.randn(b, self.dim_z, device=self.device)
                loss_g = -self.D(self.G(z, yb), yb).mean()
                loss_g.backward()
                opt_g.step()

                history["loss_d"].append(float(ld))
                history["loss_g"].append(float(loss_g.item()))
        return history

    @torch.no_grad()
    def sample(self, n, y=None, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        if y is None:
            y = torch.randint(0, self.n_events, (n,), device=self.device)
        yb = self._onehot(y)
        z = torch.randn(n, self.dim_z, device=self.device)
        fake = self.G(z, yb)                      # (n, 1, H, W) in [0,1]
        return fake.squeeze(1).cpu().numpy()
