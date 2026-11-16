from __future__ import annotations

import argparse          # 命令行参数
import math              # cosine 学习率
import time              # 计时 / tokens/s
from pathlib import Path # 路径拼接
import json              # 可选：存 loss 曲线

import numpy as np

import torch
import torch.nn.functional as F     # F.cross_entropy

from src.config import MiniGPTConfig
from src.model import MiniGPT, save_checkpoint
from src.tokenizer import build_tokenizer, BPETokenizer

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / 'ckpt'
DATA = ROOT / 'data'
TOK_PATH = ROOT / "ckpt" / "tokenizer.json"

def parse_args():
    ap = argparse.ArgumentParser(description="mini-GPT 预训练")
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--block_size', type=int, default=128, choices=[64, 128, 256])
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--grad_clip', type=float, default=1.0)
    ap.add_argument('--eval_every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--D_m', type=int, default=128)
    ap.add_argument('--H', type=int, default=4)
    ap.add_argument('--n_layers', type=int, default=4)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--tokenizer', default=str(TOK_PATH))
    ap.add_argument('--tag', default='', help='实验标签：best_<tag>.pt / train_log_<tag>.json')
    ap.add_argument('--pos', default='rope', choices=['rope', 'abs'])
    ap.add_argument('--ids', action='store_true',
                    help='直接读 data/{train,dev}_ids.npy（已用 encode_corpus.py 预编码）')
    ap.add_argument('--max_train_windows', type=int, default=0,
                    help='限制训练集评估窗口数（0=全部；大数据集用来控评估开销）')
    ap.add_argument('--max_dev_windows', type=int, default=0)
    return ap.parse_args()

def get_tokenizer(path=TOK_PATH, n_merges=768):
    path = Path(path)
    if path.exists():
        return BPETokenizer.from_pretrained(path)
    vocab, merges = build_tokenizer(DATA / 'train.txt', n_merges)
    tok = BPETokenizer(vocab, merges)
    tok.save(path)
    return tok

def load_data(tok: BPETokenizer):
    train_text = (DATA / 'train.txt').read_text(encoding='utf-8')
    dev_text = (DATA / 'dev.txt').read_text(encoding='utf-8')
    return (torch.tensor(tok.encode(train_text),dtype=torch.long),
            torch.tensor(tok.encode(dev_text),dtype=torch.long))

def get_batch(data, batch_size, block_size, device): # data是整个数据集, 1维张量
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)) # len(data) - block_size - 1 防止 y 越界
    x = torch.stack([data[i: i + block_size] for i in ix])
    y = torch.stack([data[i + 1: i + 1 + block_size] for i in ix]) # x 的答案
    return x.to(device), y.to(device)

def make_group(model):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() > 1 else no_decay).append(param)
    group = [
        {'params': decay, 'weight_decay': 0.1},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    return group

def lr_at(step, args):
    lr_min = args.lr * 0.1
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return lr_min + 0.5 * (args.lr - lr_min) * (1 + math.cos(math.pi * progress))

def make_windows(data, block_size):
    n = len(data) // (block_size + 1)
    return data[: n * (block_size + 1)].view(n, -1)

@torch.no_grad()
def evaluate(model, windows, batch_size, device):
    """windows: 预先切好的 (n_win, block_size+1) 张量，第 0 维不同时，互不重叠。"""
    model.eval()
    nll, n_tok = 0.0, 0
    for i in range(0, len(windows), batch_size):
        w = windows[i:i + batch_size].to(device)
        x, y = w[:, :-1], w[:, 1:]
        logits = model(x) # (B, T, V)
        nll += F.cross_entropy(logits.flatten(0, 1), # (B*T, V)
                               y.flatten(), # (B*T,)
                               reduction='sum').item()
        n_tok += y.numel()
    model.train() # 恢复训练状态
    return nll / n_tok

def train(args):
    """主循环：前向 → loss → 反向 → clip → step → 定期 eval → 存最优。"""
    tokenizer = get_tokenizer(args.tokenizer)
    cfg = MiniGPTConfig(
        vocab_size=tokenizer.vocab_size,
        D_m=args.D_m, H=args.H, n_layers=args.n_layers,
        block_size=args.block_size, dropout=args.dropout,
        pos_encoding=args.pos,
    )
    print(f"模型: D_m={cfg.D_m} H={cfg.H} 层={cfg.n_layers} dropout={cfg.dropout} "
          f"| vocab={cfg.vocab_size} | pos={cfg.pos_encoding} "
          f"| 参数量 {cfg.num_params()/1e6:.2f}M", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    best_path = CKPT / f"best{suffix}.pt"
    log_path = CKPT / f"train_log{suffix}.json"
    if args.ids:
        train_data = torch.from_numpy(np.load(DATA / "train_ids.npy")).long()
        dev_data = torch.from_numpy(np.load(DATA / "dev_ids.npy")).long()
        print(f"预编码数据: train {len(train_data):,} tokens | dev {len(dev_data):,} tokens",
              flush=True)
    else:
        train_data, dev_data = load_data(tokenizer)
    model = MiniGPT(cfg).to(args.device)
    optimizer = torch.optim.AdamW(make_group(model), lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    train_win = make_windows(train_data, args.block_size)
    dev_win = make_windows(dev_data, args.block_size)
    # 大数据集上限制评估窗口数，避免每个 eval 点都扫全量
    if args.max_train_windows:
        train_win = train_win[: args.max_train_windows]
    if args.max_dev_windows:
        dev_win = dev_win[: args.max_dev_windows]
    print(f"评估窗口: train {len(train_win):,} | dev {len(dev_win):,}", flush=True)
    log = []
    best_dev =float('inf')
    for step in range(args.steps):
        lr = lr_at(step, args)
        for g in optimizer.param_groups:
            g['lr'] = lr

        if step % args.eval_every == 0 or step == args.steps - 1:
            train_loss = evaluate(model, train_win, args.batch_size, args.device)
            dev_loss = evaluate(model, dev_win, args.batch_size, args.device)
            log.append({
                'step': step,
                'train_loss': train_loss,
                'dev_loss': dev_loss,
                'train_ppl': math.exp(train_loss),
                'dev_ppl': math.exp(dev_loss),
                'lr': lr
            })
            if dev_loss < best_dev:
                best_dev = dev_loss
                save_checkpoint(
                    model,
                    tokenizer,
                    best_path,
                    str(Path(args.tokenizer).resolve())
                )
            print(f"step {step:4d} | lr {lr:.2e} | train ppl {math.exp(train_loss):7.2f} "
                  f"| dev ppl {math.exp(dev_loss):7.2f} | best {math.exp(best_dev):7.2f}",
                  flush=True)

        x, y = get_batch(train_data, args.batch_size, args.block_size, args.device)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    log_path.write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"完成: best dev ppl {math.exp(best_dev):.2f} | {log_path}", flush=True)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    train(args)

if __name__ == '__main__':
    main()