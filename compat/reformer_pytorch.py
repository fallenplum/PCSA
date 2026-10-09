"""Small import-only compatibility shim for the unused Reformer layer.

BatteryMFormer's matched M8 path imports ``LSHSelfAttention`` but the active
decoder uses ACFullAttention.  The shim keeps the vendor module importable
without adding an unrelated dependency or changing the active architecture.
"""
import torch
from torch import nn

class LSHSelfAttention(nn.Module):
    def __init__(self, dim, heads=8, bucket_size=4, n_hashes=4, causal=False, **kwargs):
        super().__init__()
        self.proj = nn.Identity()
    def forward(self, x, *args, **kwargs):
        return self.proj(x)
