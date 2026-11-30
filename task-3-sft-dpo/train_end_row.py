"""只训练 `<|im_end|>` 对应的那一行输出权重（diagnosis §5 第 2 条的变体）。

思路
----
Qwen 的 `embed_tokens` 与 `lm_head` **共享同一张 (151936, 896) 权重**（tied embedding）。
LoRA 冻结了这张表，只改 attention 的 q/v —— 于是「隐状态能不能区分结尾」有了，
「结尾那个 token 的分数能不能排第一」改不了。实测有 2,235 个词表项与该行余弦相似度
> 0.999999，把概率摊薄了（结尾处这组合计 34.9%，`<|im_end|>` 只有 0.0156%）。

本脚本不碰整张表（那是 1.36 亿参数 / 27.6%），而是只加一个 **896 维的 delta**，
前向时把它加到 `<|im_end|>` 那一列的 logit 上：

    logits[..., 151645] += h_t · delta

等价于「只放开这一行权重」，且只多 896 个可训参数（+0.0002%）。

起点与冻结
----------
从 **DPO 权重**（`ckpt/dpo`）出发，**冻结全部 LoRA**，只训 delta。
这样 DPO 学到的偏好完全保留，变量被隔离到只剩「那一行」。

用法
----
    python train_end_row.py --limit 2000 --steps 250

产物：`ckpt/end_row/delta.pt`（delta + meta），供 `runs/eval_end_row.py` 评测。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import DPO_CKPT_DIR, MODEL_DIR, MOSS_JSONL, RUNS_DIR, IGNORE_INDEX, IM_END
from src.data import iter_moss_conversations
from src.lora import inject_lora, save_adapter
from train_sft import SFTDataset, expand_to_single_turn, make_collate

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

END_ROW_DIR = Path(__file__).resolve().parent / "ckpt" / "end_row"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=2000, help="单轮训练样本数")
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=250, help="optimizer step 上限")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


def build_dpo_model():
    """base + DPO 的 LoRA（全部冻结）。"""
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    ckpt = torch.load(DPO_CKPT_DIR / "adapter.pt", map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    inject_lora(model, target_modules=meta["target_modules"], r=meta["r"],
                alpha=meta["alpha"], lora_dropout=meta["lora_dropout"])
    missing, unexpected = model.load_state_dict(ckpt["lora"], strict=False)
    assert not unexpected, f"未预期键: {unexpected[:3]}"
    assert not [k for k in missing if "lora_" in k], "有 LoRA 张量没被覆盖"
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()          # delta 训练不需要 dropout
    return model, meta


def attach_delta(model, dtype=torch.bfloat16):
    """在 lm_head 上挂 delta：把 h·delta 加到第 IM_END 列的 logit。"""
    hidden = model.config.hidden_size
    delta = nn.Parameter(torch.zeros(hidden, dtype=dtype, device="cuda"))

    def hook(module, inputs, output):
        h = inputs[0]                                  # (B, T, 896)
        add = (h @ delta).unsqueeze(-1)                # (B, T, 1)
        idx = torch.full((h.shape[0], h.shape[1], 1), IM_END,
                         dtype=torch.long, device=h.device)
        return output.scatter_add(-1, idx, add.to(output.dtype))

    model.lm_head.register_forward_hook(hook)
    return delta


@torch.no_grad()
def probe(model, loader, n_batches=8):
    """统计：结尾位置的 p(im_end) 与正文位置的平均 p(im_end)。"""
    end_p, body_p, n_end = [], [], 0
    for i, batch in enumerate(loader):
        ids = batch["input_ids"].to("cuda")
        att = batch["attention_mask"].to("cuda")
        lab = batch["labels"].to("cuda")
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
        tgt = lab[:, 1:]
        m = tgt != IGNORE_INDEX
        rows = logits[m].float()                        # (M, V)
        p = F.softmax(rows, dim=-1)[:, IM_END]
        t = tgt[m]
        end_p.append(p[t == IM_END])
        body_p.append(p[t != IM_END])
        n_end += int((t == IM_END).sum())
        if i + 1 >= n_batches:
            break
    end_p = torch.cat(end_p) if end_p else torch.tensor([], device="cuda")
    body_p = torch.cat(body_p) if body_p else torch.tensor([], device="cuda")
    return (end_p.mean().item() if end_p.numel() else 0.0,
            body_p.mean().item() if body_p.numel() else 0.0,
            n_end)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model, dpo_meta = build_dpo_model()
    delta = attach_delta(model)

    # --limit 指【单轮样本数】。一条对话平均展开 5.9 个单轮样本，所以多取一些对话。
    n_conv = max(200, args.limit // 5 + 250)
    convs = list(iter_moss_conversations(MOSS_JSONL, n_conv))
    singles = expand_to_single_turn(convs)
    train_data = singles[: args.limit]
    hold_data = singles[args.limit: args.limit + 400]
    assert len(train_data) == args.limit, f"只取到 {len(train_data)} 个单轮样本"
    assert hold_data, "留出集为空"
    ds = SFTDataset(train_data, tok, args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                    collate_fn=make_collate(tok.pad_token_id))
    hold = DataLoader(SFTDataset(hold_data, tok, args.max_len), batch_size=2,
                      shuffle=False, num_workers=0,
                      collate_fn=make_collate(tok.pad_token_id))

    steps = min(args.steps, max(1, len(dl) // args.grad_accum))
    opt = torch.optim.Adam([delta], lr=args.lr)
    print(f"训练样本 {len(train_data)} 单轮（来自 {args.limit} 条对话），"
          f"留出 {len(hold_data)} 单轮")
    print(f"micro-batch {len(dl)} 个 -> optimizer step {steps} 个 | lr={args.lr}")
    print(f"delta: {delta.numel()} 个参数（+{delta.numel() / 494032768:.6%}）")

    e0, b0, n_end = probe(model, hold)
    print(f"\n[step 0] 结尾位置 p(im_end) = {e0:.6f}   正文位置 = {b0:.8f}   "
          f"（{n_end} 个结尾位置）\n")

    t0 = time.time()
    step = micro = 0
    run = 0.0
    while step < steps:
        for batch in dl:
            logits = model(input_ids=batch["input_ids"].to("cuda"),
                           attention_mask=batch["attention_mask"].to("cuda")).logits
            tgt = batch["labels"].to("cuda")[:, 1:]
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                   tgt.reshape(-1), ignore_index=IGNORE_INDEX)
            (loss / args.grad_accum).backward()
            run += loss.item()
            micro += 1
            if micro % args.grad_accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0 or step == 1:
                    e, b, _ = probe(model, hold, n_batches=3)
                    print(f"step {step:>3}/{steps}  loss {run / args.grad_accum:.4f}  "
                          f"|delta| {delta.norm().item():.3f}  "
                          f"结尾 p {e:.5f}  正文 p {b:.8f}  "
                          f"{time.time() - t0:.0f}s")
                run = 0.0
                if step >= steps:
                    break
        else:
            continue
        break

    e1, b1, _ = probe(model, hold)
    print(f"\n[step {step}] 结尾位置 p(im_end) = {e1:.6f}   正文位置 = {b1:.8f}")
    print(f"  结尾 p 提升 {e1 / max(e0, 1e-9):.1f}x，正文 p 提升 {b1 / max(b0, 1e-12):.1f}x")

    END_ROW_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"from": str(DPO_CKPT_DIR), "limit": args.limit, "steps": step,
            "lr": args.lr, "n_train": len(train_data), "n_held": len(hold_data),
            "p_end_before": e0, "p_end_after": e1,
            "p_body_before": b0, "p_body_after": b1}
    torch.save({"delta": delta.detach().cpu(), "meta": meta},
               END_ROW_DIR / "delta.pt")
    (END_ROW_DIR / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存 {END_ROW_DIR / 'delta.pt'}")


if __name__ == "__main__":
    main()
