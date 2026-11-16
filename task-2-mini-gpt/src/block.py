import torch
import torch.nn as nn

from .attention import CausalMultiHeadAttention

class TransformerBlock(nn.Module):
    def __init__(self, D_m, H, D_ff, dropout=0.1, max_seq_len=1024, rope_base=10000,
                 use_rope=True):
        super().__init__()
        self.attn = CausalMultiHeadAttention(D_m, H, dropout=dropout, max_seq_len=max_seq_len,
                                             rope_base=rope_base, use_rope=use_rope)
        self.ln1 = nn.LayerNorm(D_m)
        self.ln2 = nn.LayerNorm(D_m)
        self.ffn = nn.Sequential(
            nn.Linear(D_m, D_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(D_ff, D_m)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, kv_cache=None, start_pos=0):
        # x -> LayerNorm1 -> Attention -> Dropout -> Residual -> LayerNorm2 -> FFN -> Dropout -> Residual -> out
        x = x + self.dropout(self.attn(self.ln1(x), kv_cache, start_pos))
        x = x + self.dropout(self.ffn(self.ln2(x)))
        return x