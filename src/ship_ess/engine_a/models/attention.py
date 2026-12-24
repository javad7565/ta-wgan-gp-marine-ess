import torch
import torch.nn as nn


class SelfAttention2d(nn.Module):
    """SAGAN-style self-attention over a (B, C, H, W) feature map.

    Computes query/key/value via 1x1 convolutions, a spatial attention map
    (softmax over all H*W positions), and adds the attended value back with a
    learnable scalar gamma (initialized to 0, so the block starts as identity
    and learns how much attention to inject).
    """

    def __init__(self, in_channels, reduction=8):
        super().__init__()
        self.in_channels = in_channels
        c_attn = max(1, in_channels // reduction)
        self.query = nn.Conv2d(in_channels, c_attn, kernel_size=1)
        self.key = nn.Conv2d(in_channels, c_attn, kernel_size=1)
        self.value = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        q = self.query(x).view(B, -1, N).permute(0, 2, 1)   # (B, N, c_attn)
        k = self.key(x).view(B, -1, N)                        # (B, c_attn, N)
        attn = self.softmax(torch.bmm(q, k))                  # (B, N, N)
        v = self.value(x).view(B, C, N)                       # (B, C, N)
        out = torch.bmm(v, attn.permute(0, 2, 1))             # (B, C, N)
        out = out.view(B, C, H, W)
        return self.gamma * out + x
