import torch
import json
import math

import torch.nn as nn

from .config import DEFAULT_TARGETS, DEFAULT_R, DEFAULT_ALPHA, DEFAULT_LORA_DROPOUT


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear,
                 r=DEFAULT_R, alpha=DEFAULT_ALPHA, dropout=DEFAULT_LORA_DROPOUT
    ):
        super().__init__()
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = self.alpha / self.r
        self.lora_A = nn.Linear(base.in_features, r, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        self.lora_B = nn.Linear(r, base.out_features, bias=False, dtype=base.weight.dtype, device=base.weight.device)
        self.dropout = nn.Dropout(p=dropout)

        a = 1.0 / math.sqrt(base.in_features)
        nn.init.uniform_(self.lora_A.weight, -a, a)
        nn.init.zeros_(self.lora_B.weight)

        base.weight.requires_grad = False
        if base.bias is not None:
            base.bias.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.scaling * self.lora_B(self.lora_A(self.dropout(x)))

def inject_lora(model: nn.Module, target_modules=DEFAULT_TARGETS,
                r: int = DEFAULT_R, alpha: int = DEFAULT_ALPHA, lora_dropout: float = DEFAULT_LORA_DROPOUT
):
    for p in model.parameters():
        p.requires_grad_(False)

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.split('.')[-1] in target_modules:
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            setattr(parent, child_name, LoRALinear(mod, r, alpha, lora_dropout))

    return model

def merge_lora(model: nn.Module):
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            parent_name, _, child_name = name.rpartition('.')
            parent = model.get_submodule(parent_name)
            W = mod.base.weight
            # nn.Linear 形状 (m, n), 则权重形状 (n, m)
            W.data += (mod.scaling * (mod.lora_B.weight @ mod.lora_A.weight))
            setattr(parent, child_name, mod.base)

    return model

def save_adapter(model, out_dir, meta):
    """只存 lora_ 张量 + meta。先写 .tmp 再 replace，中断也不会留下半个文件。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if 'lora_' in k}
    meta = dict(meta, n_lora_tensors=len(state))
    tmp = out_dir / 'adapter.pt.tmp'
    torch.save({'lora': state, 'meta': meta}, tmp)
    tmp.replace(out_dir / 'adapter.pt')
    (out_dir / 'meta.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return len(state)

