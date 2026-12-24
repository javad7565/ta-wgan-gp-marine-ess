import torch
import torch.nn as nn

from ship_ess import config
from ship_ess.engine_a.models.generator import Generator, Generator1D, match_generator_1d
from ship_ess.engine_a.models.discriminators import (
    SpatialDiscriminator, TemporalDiscriminator,
)
from ship_ess.engine_a.models.seq_discriminators import build_seq_discriminator
from ship_ess.engine_a.models.stat_losses import stat_loss


def gradient_penalty(critic, real, fake, *critic_args):
    """Two-sided WGAN-GP penalty E[(||grad_interp||_2 - 1)^2] on a random
    interpolation between real and fake. `critic` is called as
    `critic(interp, *critic_args)`; pass the label for the conditional critic and
    nothing for the unconditional one."""
    B = real.shape[0]
    eps = torch.rand(B, *([1] * (real.dim() - 1)), device=real.device)
    interp = (eps * real + (1.0 - eps) * fake).requires_grad_(True)
    scores = critic(interp, *critic_args)
    grads = torch.autograd.grad(
        outputs=scores,
        inputs=interp,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grads = grads.reshape(B, -1)
    return ((grads.norm(2, dim=1) - 1.0) ** 2).mean()


class TAWGANGP(nn.Module):
    """Folded WGAN-GP family: generator + folded discriminator ``Ds`` +
    optional sequence-domain signal (a sequence discriminator ``Dt`` and/or a
    statistic-matching loss).

    L_D = [Ds(fake) - Ds(real) + lambda_gp*GP_s]
          + alpha*(Dt(fake) - Dt(real)) + lambda_gp*GP_t
    L_G = -Ds(fake) - alpha*Dt(fake) + lambda_stat*L_stat(fake, real)

    Attribute names are historical: ``Ds`` is the *folded* discriminator
    (``D_f`` in the paper) and ``Dt`` the *sequence* discriminator
    (``D_s`` in the draft); ``D_fold`` / ``D_seq`` are aliases.

    Defaults reproduce the earlier TA-WGAN-GP. Options:
      h, w            fold shape (``h*w == seq_len``)
      attn_at         generator attention on the "output" (earlier model) or "feature" map
      d_attention     attention in the folded discriminator (default: use_attention)
      seq_disc        "cnn" | "cnn_cond" | "tcn" | "gru" | "transformer" | "spectral"
      seq_disc_kwargs extra constructor args (e.g. width, n_layers, head)
      use_folded      False drops the folded discriminator (variant V12)
      folded_fc_width widens the folded discriminator (capacity control V11)
      stat_losses     dict name -> weight over {"acf", "psd", "ramp"} (V7-V10)
      lambda_stat     global weight of the statistic loss
      stat_cfg        dict with acf_lags / ramp_horizons (steps), psd_mask
      generator       "folded" (default) | "1d": the unfolded control generator of Exp 2.5
                      (``Generator1D``, parameter-matched); with use_folded=False nothing sees the fold
    """

    def __init__(self, dim_z=100, n_events=5, seq_len=576,
                 lambda_gp=10.0, alpha_temporal=0.5,
                 use_temporal=True, use_attention=True, use_spectral_norm=False,
                 h=None, w=None, attn_at="output", d_attention=None,
                 seq_disc="cnn", seq_disc_kwargs=None,
                 use_folded=True, folded_fc_width=1024,
                 stat_losses=None, lambda_stat=1.0, stat_cfg=None, generator="folded"):
        super().__init__()
        h = config.EA_H if h is None else int(h)
        w = config.EA_W if w is None else int(w)
        if h * w != seq_len:
            raise ValueError(f"fold {h} x {w} does not match seq_len {seq_len}")
        if not (use_folded or use_temporal):
            raise ValueError("need at least one discriminator")
        self.dim_z = dim_z
        self.n_events = n_events
        self.seq_len = seq_len
        self.h, self.w = h, w
        self.lambda_gp = lambda_gp
        self.alpha_temporal = alpha_temporal
        self.use_temporal = use_temporal
        self.use_folded = use_folded
        self.seq_disc = seq_disc
        self.seq_cond = seq_disc == "cnn_cond"
        self.stat_losses = dict(stat_losses or {})
        self.lambda_stat = lambda_stat
        self.stat_cfg = dict(stat_cfg or {})
        self.stat_cfg.setdefault("acf_lags", list(range(1, min(49, seq_len // 2))))
        self.stat_cfg.setdefault("ramp_horizons", [1, 3, 6])

        d_attention = use_attention if d_attention is None else d_attention
        if generator == "folded":
            self.G = Generator(dim_z, n_events, use_attention=use_attention,
                               h=h, w=w, attn_at=attn_at)
        elif generator == "1d":
            if use_attention:
                raise ValueError("the 1-D generator has no attention option")
            base_ch, _, _ = match_generator_1d(h, w, dim_z, n_events)
            self.G = Generator1D(dim_z, n_events, base_ch=base_ch, h=h, w=w)
        else:
            raise ValueError(f"generator must be 'folded' or '1d', got {generator!r}")
        self.Ds = (SpatialDiscriminator(n_events, use_spectral_norm=use_spectral_norm,
                                        use_attention=d_attention, h=h, w=w,
                                        fc_width=folded_fc_width)
                   if use_folded else None)
        # Dt is built even when unused (use_temporal=False) so earlier ablation
        # code and checkpoints keep working; it is excluded from the optimizer
        # and from parameter counts (see discriminator_parameters).
        kind = seq_disc if use_temporal else "cnn"
        self.Dt = build_seq_discriminator(kind, seq_len, n_events=n_events,
                                          use_spectral_norm=use_spectral_norm,
                                          **(seq_disc_kwargs or {}))

    # ---- names -------------------------------------------------
    @property
    def D_fold(self):
        return self.Ds

    @property
    def D_seq(self):
        return self.Dt

    def discriminator_parameters(self):
        """Parameters of the discriminators that are actually used."""
        params = []
        if self.use_folded:
            params += list(self.Ds.parameters())
        if self.use_temporal:
            params += list(self.Dt.parameters())
        return params

    def n_params(self):
        """Parameter counts of the parts that are used."""
        g = sum(p.numel() for p in self.G.parameters())
        f = sum(p.numel() for p in self.Ds.parameters()) if self.use_folded else 0
        s = sum(p.numel() for p in self.Dt.parameters()) if self.use_temporal else 0
        return {"G": g, "D_fold": f, "D_seq": s, "total": g + f + s}

    def sample_z(self, batch, device=None):
        return torch.randn(batch, self.dim_z, device=device)

    def _seq_score(self, x, y):
        return self.Dt(x, y) if self.seq_cond else self.Dt(x)

    def discriminator_loss(self, real, y):
        B = real.shape[0]
        z = self.sample_z(B, real.device)
        fake = self.G(z, y).detach()
        loss = real.new_zeros(())
        if self.use_folded:
            ds_term = self.Ds(fake, y).mean() - self.Ds(real, y).mean()
            gp_s = gradient_penalty(self.Ds, real, fake, y)
            loss = loss + ds_term + self.lambda_gp * gp_s
        if self.use_temporal:
            dt_term = self._seq_score(fake, y).mean() - self._seq_score(real, y).mean()
            if self.seq_cond:
                gp_t = gradient_penalty(self.Dt, real, fake, y)
            else:
                gp_t = gradient_penalty(lambda x: self.Dt(x), real, fake)
            loss = loss + self.alpha_temporal * dt_term + self.lambda_gp * gp_t
        return loss

    def generator_loss(self, batch, y, real=None):
        z = self.sample_z(batch, y.device)
        fake = self.G(z, y)
        loss = fake.new_zeros(())
        if self.use_folded:
            loss = loss - self.Ds(fake, y).mean()
        if self.use_temporal:
            loss = loss - self.alpha_temporal * self._seq_score(fake, y).mean()
        if self.stat_losses and real is not None:
            loss = loss + self.lambda_stat * stat_loss(fake, real, self.stat_losses,
                                                       self.stat_cfg)
        return loss


# name.
FoldedWGAN = TAWGANGP
