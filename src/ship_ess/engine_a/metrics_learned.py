"""Learned time-series generation metrics (Phase 0.6), as defined for TimeGAN
(Yoon et al., 2019) and collected in TSGBench (Ang et al., 2023).

* ``discriminative_score``: a post-hoc GRU classifier is trained to tell real
  from generated windows; the score is |held-out accuracy - 0.5| (0 = the
  classifier cannot tell them apart).
* ``predictive_score``: a GRU one-step-ahead predictor is trained on generated
  windows and tested on real windows (train on synthetic, test on real); the
  score is the mean absolute error on real data.

Both are stochastic; pass ``seed`` and report them over several seeds. The
Context-FID (needs a TS2Vec encoder) is not implemented yet.
"""
import numpy as np
import torch
import torch.nn as nn


class _GRUHead(nn.Module):
    def __init__(self, hidden, out_dim, per_step):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)
        self.per_step = per_step

    def forward(self, x):                                 # x (B, T, 1)
        h, _ = self.gru(x)
        return self.fc(h) if self.per_step else self.fc(h[:, -1])


def _seq(X, device):
    X = np.asarray(X, dtype=np.float32).reshape(len(X), -1, 1)
    return torch.as_tensor(X, device=device)


def discriminative_score(real, gen, hidden=None, iters=2000, batch=128, seed=0,
                         device="cpu", lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R, G = _seq(real, device), _seq(gen, device)
    hidden = hidden or max(4, R.shape[1] // 2 if R.shape[1] < 64 else 32)
    n = min(len(R), len(G))
    R, G = R[rng.permutation(len(R))[:n]], G[rng.permutation(len(G))[:n]]
    X = torch.cat([R, G])
    y = torch.cat([torch.ones(n), torch.zeros(n)]).to(device)
    perm = torch.as_tensor(rng.permutation(2 * n), device=device)
    n_tr = int(0.8 * 2 * n)
    tr, te = perm[:n_tr], perm[n_tr:]
    net = _GRUHead(hidden, 1, per_step=False).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(iters):
        b = tr[torch.as_tensor(rng.integers(0, n_tr, size=min(batch, n_tr)), device=device)]
        opt.zero_grad()
        loss = lossf(net(X[b]).squeeze(1), y[b])
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = ((net(X[te]).squeeze(1) > 0).float() == y[te]).float().mean().item()
    return float(abs(acc - 0.5))


def predictive_score(real, gen, hidden=None, iters=2000, batch=128, seed=0,
                     device="cpu", lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    R, G = _seq(real, device), _seq(gen, device)
    hidden = hidden or max(4, R.shape[1] // 2 if R.shape[1] < 64 else 32)
    net = _GRUHead(hidden, 1, per_step=True).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(iters):
        b = torch.as_tensor(rng.integers(0, len(G), size=min(batch, len(G))), device=device)
        x = G[b]
        opt.zero_grad()
        loss = (net(x[:, :-1]) - x[:, 1:]).abs().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        mae = (net(R[:, :-1]) - R[:, 1:]).abs().mean().item()
    return float(mae)
