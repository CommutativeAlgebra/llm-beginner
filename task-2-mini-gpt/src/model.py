import torch
import torch.nn as nn

from pathlib import Path
from dataclasses import asdict

from .config import MiniGPTConfig
from .block import TransformerBlock
from .attention import KVCache
from .sampling import sample

class MiniGPT(nn.Module):
    def __init__(self, cfg: MiniGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.D_m)
        self.pos_emb = (nn.Embedding(cfg.block_size + 1, cfg.D_m)
                        if cfg.pos_encoding == "abs" else None)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(cfg.D_m, cfg.H, cfg.D_ff, cfg.dropout,
                             cfg.block_size + 1, cfg.rope_base,
                             use_rope=(cfg.pos_encoding == "rope"))
            for _ in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.D_m)
        self.lm_head = nn.Linear(cfg.D_m, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def block_size(self):
        return self.cfg.block_size

    def forward(self, ids, kv_cache=None, return_cache=False):
        caches = kv_cache
        if caches is None and return_cache:
            caches = [KVCache() for _ in self.blocks]

        start_pos = 0 if caches is None else caches[0].seq_len

        x = self.tok_emb(ids)
        if self.pos_emb is not None:
            pos = torch.arange(start_pos, start_pos + ids.size(1), device=ids.device)
            x = x + self.pos_emb(pos)[None]
        x = self.dropout(x)
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i], start_pos=start_pos)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return (logits, caches) if return_cache else logits

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens=64, top_k=None, top_p=None,
                 temperature=1.0, use_cache=True):
        self.eval()
        ids, caches = prompt_ids, None
        for _ in range(max_new_tokens):
            if use_cache:
                inp = ids if caches is None else ids[:, -1:]
                logits, caches = self(inp, kv_cache=caches, return_cache=True)
            else:
                # 关掉 cache：每一步都把完整序列重新前向一遍
                logits = self(ids)
            next_id = sample(logits[:, -1], temperature, top_k, top_p)
            ids = torch.cat([ids, next_id[:, None]], dim=-1)
        return ids

def save_checkpoint(model, tokenizer, path, tokenizer_path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'cfg': asdict(model.cfg),
        'state_dict': model.state_dict(),
        'tokenizer_path': str(tokenizer_path),
    }, path)

def load_for_eval(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    cfg = MiniGPTConfig.from_dict(ckpt['cfg'])
    model = MiniGPT(cfg)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    from .tokenizer import BPETokenizer
    tok_path = Path(ckpt['tokenizer_path'])
    if not tok_path.is_absolute():
        # 相对路径按「任务目录」解析（ckpt/ 的上一级），这样仓库在别的机器上也能跑
        tok_path = Path(ckpt_path).resolve().parent.parent / tok_path
    tokenizer = BPETokenizer.from_pretrained(str(tok_path))
    return model, tokenizer