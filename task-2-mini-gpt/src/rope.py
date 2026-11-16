import torch

def build_rope_cache(seq_len, head_dim, base=10000.0, device=None):
    """返回 (cos, sin)，形状均为 (seq_len, head_dim // 2)。"""
    # 每个维度频率不同, 从而用多维信息拼出唯一位置关系
    j = torch.arange(head_dim // 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (base ** (2 * j / head_dim)) # θ_j = base^(-2j/D)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freq = torch.outer(pos, inv_freq) # pos.t @ inv_freq (T, D/2)
    return freq.cos(), freq.sin()

# [x1']   [cos  −sin] [x1]
# [x2'] = [sin   cos] [x2]
def apply_rope(x, cos, sin, offset=0):
    """x: (B,H,T,D): cos/sin: (>=offset+T, D/2)"""
    T = x.size(-2)
    # offset 是当前这段输入在整个序列里的起始绝对位置
    c = cos[offset:offset+T].to(x.dtype)[None, None] # (1,1,T,D/2)
    s = sin[offset:offset+T].to(x.dtype)[None, None]
    c = torch.cat([c, c], dim=-1)
    s = torch.cat([s, s], dim=-1)
    x1 = x[..., : x.size(-1) // 2]
    x2 = x[..., x.size(-1) // 2:]
    return x * c + torch.cat([-x2, x1], dim=-1) * s # Hadamard 积