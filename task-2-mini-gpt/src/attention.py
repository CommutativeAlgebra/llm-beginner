import torch
import torch.nn as nn
import torch.nn.functional as F

from .rope import build_rope_cache, apply_rope

class KVCache(nn.Module):
    def __init__(self):
        super().__init__()
        self.k = None
        self.v = None

    def update(self, k, v):
        if self.k is None:
            self.k = k
            self.v = v
        else:
            self.k = torch.cat([self.k, k], dim=-2)
            self.v = torch.cat([self.v, v], dim=-2)
        return self.k, self.v

    @property
    def seq_len(self): # 序列长度 T
        return 0 if self.k is None else self.k.size(-2)

class CausalMultiHeadAttention(nn.Module):
    def __init__(self, D_m, H, dropout=0.0, max_seq_len=1024, rope_base=10000.0,
                 use_rope=True):
        super().__init__()
        self.D_m = D_m
        self.H = H
        self.D_k = D_m // H
        self.use_rope = use_rope

        self.W_q = nn.Linear(D_m, D_m, bias=False)
        self.W_k = nn.Linear(D_m, D_m, bias=False)
        self.W_v = nn.Linear(D_m, D_m, bias=False)
        self.W_o = nn.Linear(D_m, D_m, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.D_k ** -0.5

        cos, sin = build_rope_cache(max_seq_len, self.D_k, rope_base)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)

    def forward(self, x, kv_cache=None, start_pos=0):
        B, T, _ = x.shape # (B, T, D_m)
        q = self.W_q(x).view(B, T, self.H, self.D_k).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.H, self.D_k).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.H, self.D_k).transpose(1, 2)

        if self.use_rope:
            q = apply_rope(q, self.cos, self.sin, start_pos)
            k = apply_rope(k, self.cos, self.sin, start_pos)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=(T > 1),
            scale=self.scale
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.D_m)
        out = self.W_o(out)
        return out