import torch
import torch.nn.functional as F
import argparse
import json
import sys
import time

from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from torch.utils.data import Dataset, DataLoader

from src.config import MODEL_DIR, SFT_DIR, DPO_JSON, DPO_CKPT_DIR, RUNS_DIR
from src.lora import inject_lora, save_adapter
from src.data import iter_dpo_pairs

# Windows 控制台默认 CP936，中文日志会乱码
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=3000)
    ap.add_argument('--max_len', type=int, default=768)
    ap.add_argument('--batch_size', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--grad_accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight_decay', type=float, default=0)
    ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log_every', type=int, default=5, help='每几个 optimizer step 打一行')
    ap.add_argument('--save_every', type=int, default=0, help='每 N 步存一次 ckpt/dpo；0=只在最后')
    ap.add_argument('--max_grad_norm', type=float, default=10)
    return ap.parse_args()

def load_sft_adapter(model, ckpt_dir=SFT_DIR):
    ckpt = torch.load(ckpt_dir / 'adapter.pt', map_location='cpu', weights_only=True)
    meta = ckpt['meta']

    inject_lora(model, target_modules=meta['target_modules'],
                r=meta['r'], alpha=meta['alpha'], lora_dropout=meta['lora_dropout'])

    missing, unexpected = model.load_state_dict(ckpt['lora'], strict=False)

    # checkpoint 里的键在模型里必须都能找到（否则权重被静默丢弃）
    assert not unexpected, f"checkpoint 里这些键在模型中不存在: {unexpected[:3]}"
    # 模型里的 LoRA 张量必须都被 checkpoint 覆盖（否则那些层是随机初始化的）
    lora_missing = [k for k in missing if 'lora_' in k]
    assert not lora_missing, f"这些 LoRA 张量没被 checkpoint 覆盖: {lora_missing[:3]}"
    # 两条合起来：数量必须严格相等
    n_lora = sum(1 for k in model.state_dict() if 'lora_' in k)
    assert n_lora == len(ckpt['lora']), f"模型有 {n_lora} 个 LoRA 张量，checkpoint 是 {len(ckpt['lora'])} 个"

    return meta

def build_sft_model(trainable: bool):
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, device_map='cuda')
    model.config.use_cache = False
    meta = load_sft_adapter(model)

    if not trainable:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

    return model, meta

def build_dpo_dataset(tok, max_len, limit=None):
    pairs = list(iter_dpo_pairs(DPO_JSON, tok, max_len, limit))
    print(f"载入 {len(pairs)} 对 (max_len={max_len})")
    if limit and len(pairs) < limit:
        print(f"  ⚠️  数据不够 {limit} 条")
    return pairs

def sequence_logprob(model, input_ids, attention_mask, labels, chunk=128):
    """整条回答的 log 概率之和，(B,)。分块算 log_softmax，避免 (B,T,V) fp32 一次吃满显存。"""
    out = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = out.logits[:, :-1]     # 注意：切【序列维】。写 [..., :-1] 会把词表 V 切掉一个！
    target = labels[:, 1:]          # (B, T-1)，同样切序列维
    total = torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    for s in range(0, logits.shape[1], chunk):
        lg = logits[:, s:s + chunk].float()      # 只有 (B, chunk, V) 是 fp32
        tg = target[:, s:s + chunk]
        lp = F.log_softmax(lg, dim=-1)
        picked = lp.gather(-1, tg.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        total = total + (picked * (tg != -100)).sum(-1)
    return total

def dpo_loss(pol_c, pol_r, ref_c, ref_r, beta):
    # -log σ(β·(log π/π_ref(chosen) - log π/π_ref(rejected)))
    lr_c = pol_c - ref_c
    lr_r = pol_r - ref_r
    margin = beta * (lr_c - lr_r)
    loss = -F.logsigmoid(margin).mean()
    return loss, margin.detach() # margin 拿来画曲线

class DPODataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs # list[(p, c, r)]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        p, c, r = self.pairs[i]
        return {
            'chosen_ids': p + c,
            'chosen_labels': [-100] * len(p) + c,
            'rejected_ids': p + r,
            'rejected_labels': [-100] * len(p) + r
        }

def _pad_group(items, pad_id):
    """items: list[(ids, labels)] -> (B,T) 三个张量"""
    B, T = len(items), max(len(i) for i, _ in items)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    labels = torch.full((B, T), -100, dtype=torch.long)
    attn_mask = torch.zeros((B, T), dtype=torch.long)
    for k, (id, label) in enumerate(items):
        n = len(id)
        input_ids[k, :n] = torch.as_tensor(id)
        labels[k, :n] = torch.as_tensor(label)
        attn_mask[k, :n] = 1
    return input_ids, labels, attn_mask

def make_collate_dpo(pad_id):
    def collate_dpo(batch):
        c = _pad_group([(b['chosen_ids'], b['chosen_labels']) for b in batch], pad_id)
        r = _pad_group([(b['rejected_ids'], b['rejected_labels']) for b in batch], pad_id)
        return {
            'chosen': dict(zip(('input_ids', 'labels', 'attn_mask'), c)),
            'rejected': dict(zip(('input_ids', 'labels', 'attn_mask'), r)),
        }
    return collate_dpo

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
    policy, sft_meta = build_sft_model(trainable=True)
    ref, _ = build_sft_model(trainable=False)
    policy.gradient_checkpointing_enable()
    policy.enable_input_require_grads()

    ds = DPODataset(build_dpo_dataset(tok, args.max_len, args.limit))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=make_collate_dpo(tok.pad_token_id))

    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, len(dl) * args.epochs // args.grad_accum)
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, int(steps * 0.03)),
        num_training_steps=steps
    )

    step = 0
    n_trainable = sum(p.numel() for p in params)
    print(f"DPO 继承 SFT: r={sft_meta['r']} alpha={sft_meta['alpha']} "
          f"dropout={sft_meta['lora_dropout']} targets={sft_meta['target_modules']}")
    print(f"可训参数 {n_trainable:,} | beta={args.beta} | lr={args.lr} | "
          f"batch {args.batch_size} x accum {args.grad_accum}")
    print(f"pairs {len(ds)} 对 | micro-batch {len(dl)} 个 -> "
          f"optimizer step {steps} 个/epoch")
    print(f"提示：第一行日志的 loss 应为 0.6931、margin 为 0（policy == ref）\n")

    history = []            # 每个 optimizer step 一条
    t_start = time.time()
    t_mark = t_start
    run_loss = run_margin = run_acc = 0.0
    run_tokens = 0

    for epoch in range(args.epochs):
        policy.train()
        opt.zero_grad()

        for micro, batch in enumerate(dl):
            chosen = batch['chosen']
            rejected = batch['rejected']
            ids_c = chosen['input_ids'].to('cuda')
            labels_c = chosen['labels'].to('cuda')
            attn_c = chosen['attn_mask'].to('cuda')
            ids_r = rejected['input_ids'].to('cuda')
            labels_r = rejected['labels'].to('cuda')
            attn_r = rejected['attn_mask'].to('cuda')

            with torch.no_grad():
                ref_c = sequence_logprob(ref, ids_c, attn_c, labels_c)
                ref_r = sequence_logprob(ref, ids_r, attn_r, labels_r)

            pol_c = sequence_logprob(policy, ids_c, attn_c, labels_c)
            pol_r = sequence_logprob(policy, ids_r, attn_r, labels_r)

            loss, margin = dpo_loss(pol_c, pol_r, ref_c, ref_r, args.beta)
            acc = (margin > 0).float().mean()

            (loss / args.grad_accum).backward()

            # 统计：用未除 accum 的原始值
            run_loss += loss.item()
            run_margin += margin.mean().item()
            run_acc += acc.item()
            run_tokens += int(attn_c.sum()) + int(attn_r.sum())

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
                    'margin': round(run_margin / args.grad_accum, 4),
                    'acc': round(run_acc / args.grad_accum, 4),
                    'lr': cur_lr,
                    'grad_norm': round(gnorm, 4),
                    'tokens': run_tokens,
                    'tok_per_s': round(run_tokens / max(1e-9, now - t_mark), 1),
                    'elapsed_s': round(now - t_start, 1),
                }
                history.append(rec)

                if step % args.log_every == 0 or step == 1 or step == steps:
                    eta = (steps - step) * (now - t_start) / step / 60
                    print(f"epoch {epoch} step {step:>4}/{steps}  "
                          f"loss {rec['loss']:.4f}  margin {rec['margin']:+.4f}  "
                          f"acc {rec['acc']:.3f}  lr {cur_lr:.2e}  "
                          f"gnorm {gnorm:.3f}  {rec['tok_per_s']:>6.0f} tok/s  "
                          f"{rec['elapsed_s'] / 60:5.1f} min  ETA {eta:4.1f} min")

                if args.save_every and step % args.save_every == 0:
                    try:
                        n = save_adapter(policy, DPO_CKPT_DIR,
                                         build_dpo_meta(args, params, sft_meta, step))
                        # 顺手把日志也刷一次，中断时曲线不会丢
                        RUNS_DIR.mkdir(parents=True, exist_ok=True)
                        (RUNS_DIR / 'dpo_log.json').write_text(
                            json.dumps(history, ensure_ascii=False), encoding='utf-8')
                        print(f"  [ckpt] step {step} 已保存 {n} 个张量（日志已刷新）")
                    except Exception as e:
                        print(f"  [warn] 中途保存失败（不影响训练）: {e}")

                run_loss = run_margin = run_acc = 0.0
                run_tokens = 0
                t_mark = now

    total_time = time.time() - t_start
    last = history[-1] if history else None
    print(f"\n训练结束：{step} 步，耗时 {total_time / 60:.1f} 分钟"
          + (f"，最终 loss {last['loss']:.4f} margin {last['margin']:+.4f} "
             f"acc {last['acc']:.3f}" if last else ""))

    if step == 0:
        print("⚠️  一次 optimizer step 都没跑（数据太少或 grad_accum 太大），跳过保存。")
        return

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / 'dpo_log.json').write_text(
        json.dumps(history, ensure_ascii=False), encoding='utf-8')
    print(f"日志写入 {RUNS_DIR / 'dpo_log.json'}（{len(history)} 条）")

    n = save_adapter(policy, DPO_CKPT_DIR,
                     build_dpo_meta(args, params, sft_meta, step))
    print(f"已保存 {n} 个 LoRA 张量到 {DPO_CKPT_DIR}")

if __name__ == '__main__':
    main()