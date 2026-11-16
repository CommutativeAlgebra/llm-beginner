import argparse
import torch

from pathlib import Path

from src.model import load_for_eval

ROOT = Path(__file__).resolve().parent

STRATEGIES = [
    {'name': 'greedy', 'temperature': 0.0},
    {'name': 'temperature=0.8', 'temperature': 0.8},
    {'name': 'top_k=50', 'temperature': 1.0, 'top_k': 50},
    {'name': 'top_p=0.9', 'temperature': 1.0, 'top_p': 0.9},
]

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(ROOT / 'ckpt' / 'best.pt'))
    ap.add_argument('--prompt', default='风急天高猿啸哀')
    ap.add_argument('--max_new_tokens', type=int, default=48)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'samples.txt'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    return ap.parse_args()

def main():
    args = parse_args()
    model, tokenizer = load_for_eval(args.ckpt)   # 先落在 CPU，再搬到目标设备
    model = model.to(args.device)
    prompt_ids = torch.tensor([tokenizer.encode(args.prompt)]).to(args.device)   # (1, T) long
    print(f"device={args.device}", flush=True)

    # 生成长度不能超过 RoPE 表（长度 = block_size + 1）
    room = model.block_size + 1 - prompt_ids.size(1)
    n_new = min(args.max_new_tokens, max(1, room))
    if n_new < args.max_new_tokens:
        print(f"[提示] prompt 已占 {prompt_ids.size(1)} token，生成长度截到 {n_new}")

    lines = [f'prompt: {args.prompt}\n']
    for strategy in STRATEGIES:
        torch.manual_seed(args.seed)
        ids = model.generate(prompt_ids,
                             n_new,
                             top_k=strategy.get('top_k'),
                             top_p=strategy.get('top_p'),
                             temperature=strategy['temperature'],
        )
        text = tokenizer.decode(ids[0])      # (1, T) → 取第 0 条
        print(f"[{strategy['name']}]\n{text}\n", flush=True)
        lines.append(f"[{strategy['name']}]\n{text}\n")

    with open(args.out, 'w', encoding='utf-8') as f: f.write('\n'.join(lines))
    print(f'已写入 {args.out}')

if __name__ == "__main__":
    main()