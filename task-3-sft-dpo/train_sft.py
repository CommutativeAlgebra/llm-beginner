import torch
import argparse
import json
import sys
import time

from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader

from src.lora import inject_lora, save_adapter
from src.config import (MODEL_DIR, MOSS_JSONL, SFT_DIR, RUNS_DIR, DEFAULT_TARGETS,
                        DEFAULT_R, DEFAULT_ALPHA, DEFAULT_LORA_DROPOUT)

# Windows 控制台默认 CP936，中文日志会乱码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from src.data import iter_moss_conversations
from src.chat import format_messages, build_labels

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=5000)
    ap.add_argument('--max_len', type=int, default=768)
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--targets', type=str, default=','.join(DEFAULT_TARGETS))
    ap.add_argument('--r', type=int, default=DEFAULT_R)
    ap.add_argument('--alpha', type=int, default=DEFAULT_ALPHA)
    ap.add_argument('--lora_dropout', type=float, default=DEFAULT_LORA_DROPOUT)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight_decay', type=float, default=0)
    ap.add_argument('--grad_accum', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log_every', type=int, default=10, help='每几个 optimizer step 打印一行')
    ap.add_argument('--save_every', type=int, default=0,
                    help='每 N 个 optimizer step 存一次 ckpt/sft；0 = 只在最后存')
    ap.add_argument('--max_grad_norm', type=float, default=1.0)
    return ap.parse_args()

class SFTDataset(Dataset):
    def __init__(self, data, tok, max_len=None):
        self.data = data # list[list[dict]]
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        msgs = self.data[i]
        text = format_messages(msgs)
        ids = torch.tensor(self.tok(text).input_ids)
        labels = build_labels(ids, msgs, include_im_end=True)

        if self.max_len and len(ids) > self.max_len:
            ids = ids[:self.max_len]
            labels = labels[:self.max_len]

        return {'input_ids': ids, 'labels': labels}

def make_collate(pad_id):
    def collate(batch):
        T = max(len(b['input_ids']) for b in batch)
        B = len(batch)
        input_ids = torch.full((B, T), pad_id, dtype=torch.long)
        labels = torch.full((B, T), -100, dtype=torch.long)
        attn_mask = torch.zeros((B, T), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b['input_ids'])
            input_ids[i, :n] = b['input_ids']
            labels[i, :n] = b['labels']
            attn_mask[i, :n] = 1
        return {'input_ids': input_ids, 'labels': labels, 'attention_mask': attn_mask}
    return collate

def expand_to_single_turn(conversation: list[list[dict]]) -> list[list[dict]]:
    """把多轮对话拆成 {user_i, assistant_i} 的单轮样本"""
    out = []
    for msgs in conversation:
        for i in range(0, len(msgs) - 1, 2):
            pair = msgs[i: i + 2]
            out.append(pair)
    return out

def build_meta(args, params, steps_done):
    return {
        'stage': 'sft',
        'base_model': str(MODEL_DIR),
        'r': args.r, 'alpha': args.alpha, 'lora_dropout': args.lora_dropout,
        'target_modules': args.targets.split(','),
        'limit': args.limit, 'epochs': args.epochs, 'max_len': args.max_len,
        'batch_size': args.batch_size, 'grad_accum': args.grad_accum,
        'lr': args.lr, 'weight_decay': args.weight_decay,
        'trainable_params': sum(p.numel() for p in params),
        'steps_done': steps_done,
    }

def build_dpo_meta(args, params, sft_meta, steps_done):
    return {
        'stage': 'dpo',
        'base_model': str(MODEL_DIR),
        'sft_ckpt': str(SFT_DIR),                     # ← 从哪个 SFT 来的
        # LoRA 结构必须原样继承，否则加载不回来
        'r': sft_meta['r'],
        'alpha': sft_meta['alpha'],
        'lora_dropout': sft_meta['lora_dropout'],
        'target_modules': sft_meta['target_modules'],
        # DPO 特有
        'beta': args.beta,
        # 训练配置
        'limit': args.limit, 'epochs': args.epochs, 'max_len': args.max_len,
        'batch_size': args.batch_size, 'grad_accum': args.grad_accum,
        'lr': args.lr, 'weight_decay': args.weight_decay,
        'trainable_params': sum(p.numel() for p in params),
        'steps_done': steps_done,
    }

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        device_map='cuda'
    )
    model.config.use_cache = False
    inject_lora(model, target_modules=args.targets.split(","),
                r=args.r, alpha=args.alpha, lora_dropout=args.lora_dropout
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    data = list(iter_moss_conversations(MOSS_JSONL, args.limit))
    data = expand_to_single_turn(data)
    ds = SFTDataset(data, tok, args.max_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=make_collate(tok.pad_token_id))

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, len(dl) * args.epochs // args.grad_accum)
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, int(steps * 0.03)),
        num_training_steps=steps,
    )

    n_trainable = sum(p.numel() for p in params)
    print(f"单轮样本 {len(data)} 条（原对话 {args.limit} 条）"
          f" | batch {args.batch_size} x accum {args.grad_accum} = "
          f"{args.batch_size * args.grad_accum}")
    print(f"micro-batch {len(dl)} 个 -> optimizer step {steps} 个/epoch")
    print(f"可训参数 {n_trainable:,} / {sum(p.numel() for p in model.parameters()):,}"
          f" = {n_trainable / sum(p.numel() for p in model.parameters()):.4%}")
    print(f"lr={args.lr}  warmup={max(1, int(steps * 0.03))}  max_len={args.max_len}\n")

    history = []            # 每个 optimizer step 一条
    step = 0
    t_start = time.time()
    run_loss = 0.0          # 本 step 内累加的 loss（未除以 accum）
    run_tokens = 0          # 本 step 内处理的 token 数
    t_mark = t_start

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()

        for micro, batch in enumerate(dl):
            ids = batch['input_ids'].to('cuda')
            att = batch['attention_mask'].to('cuda')
            lab = batch['labels'].to('cuda')

            out = model(input_ids=ids, attention_mask=att, labels=lab)
            loss = out.loss / args.grad_accum
            loss.backward()

            # 记录：用未除 accum 的原始 loss，和 token 数（用于算吞吐）
            run_loss += out.loss.item()
            run_tokens += int(att.sum().item())

            if (micro + 1) % args.grad_accum == 0:
                gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
                cur_lr = sched.get_last_lr()[0]
                opt.step()
                sched.step()
                opt.zero_grad()

                step += 1
                now = time.time()
                rec = {
                    'step': step,
                    'epoch': epoch,
                    'loss': round(run_loss / args.grad_accum, 4),
                    'lr': cur_lr,
                    'grad_norm': round(gnorm, 4),
                    'tokens': run_tokens,
                    'tok_per_s': round(run_tokens / max(1e-9, now - t_mark), 1),
                    'elapsed_s': round(now - t_start, 1),
                }
                history.append(rec)

                if step % args.log_every == 0 or step == 1 or step == steps:
                    eta = (steps - step) * (now - t_start) / step / 60
                    print(f"epoch {rec['epoch']} step {step:>4}/{steps}  "
                          f"loss {rec['loss']:.4f}  lr {cur_lr:.2e}  "
                          f"gnorm {gnorm:.3f}  {rec['tok_per_s']:>6.0f} tok/s  "
                          f"{rec['elapsed_s'] / 60:5.1f} min  ETA {eta:4.1f} min")

                if args.save_every and step % args.save_every == 0:
                    try:
                        n = save_adapter(model, SFT_DIR, build_meta(args, params, step))
                        print(f"  [ckpt] step {step} 已保存 {n} 个张量")
                    except Exception as e:
                        print(f"  [warn] 中途保存失败（不影响训练）: {e}")

                run_loss = 0.0
                run_tokens = 0
                t_mark = now

    total_time = time.time() - t_start
    print(f"\n训练结束：{step} 步，耗时 {total_time / 60:.1f} 分钟，"
          f"最终 loss {history[-1]['loss'] if history else float('nan'):.4f}")

    if step == 0:
        print("⚠️  一次 optimizer step 都没跑（数据太少，或 grad_accum > micro-batch 数）。")
        print("   没有训练就保存会产生一个假的 ckpt/sft，所以跳过保存。")
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / 'sft_log.json').write_text(
        json.dumps(history, ensure_ascii=False), encoding='utf-8')
    print(f"日志写入 {RUNS_DIR / 'sft_log.json'}（{len(history)} 条）")

    out_dir = SFT_DIR
    n = save_adapter(model, out_dir, build_meta(args, params, step))
    print(f"已保存 {n} 个 LoRA 张量到 {out_dir}")

if __name__ == '__main__':
    main()