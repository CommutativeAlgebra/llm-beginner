r"""S3：KV cache 开/关的生成耗时对比。

同一 prompt、greedy 解码，比较不同 batch 与生成长度：
  - use_cache=True ：prefill 后每步只喂 1 个 token
  - use_cache=False：每步把完整序列重新前向

产物：s3_summary.txt、figures/s3_cache.png（不覆盖 samples*.txt）

用法（在 task-2-mini-gpt/ 下）：
    ..\.venv\Scripts\python.exe bench_cache.py
"""
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.model import load_for_eval

ROOT = Path(__file__).resolve().parent
PROMPT = "Once upon a time, there was a little girl named Lily."
LENGTHS = [64, 128, 192, 224]
BATCHES = [1, 8, 16, 32]
REPEAT = 2


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(model, ids, n, use_cache, device):
    sync(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(ids, n, temperature=0.0, use_cache=use_cache)
    sync(device)
    return time.perf_counter() - t0, out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok = load_for_eval(str(ROOT / "ckpt" / "best.pt"))
    model = model.to(device)
    base = torch.tensor([tok.encode(PROMPT)]).to(device)
    print(f"device={device} | prompt {base.size(1)} tokens | block={model.block_size}")

    rows = []
    for B in BATCHES:
        ids = base.repeat(B, 1)
        timed(model, ids, 4, True, device)      # 预热
        timed(model, ids, 4, False, device)
        for n in LENGTHS:
            on = min(timed(model, ids, n, True, device)[0] for _ in range(REPEAT))
            off_runs = [timed(model, ids, n, False, device) for _ in range(REPEAT)]
            off = min(r[0] for r in off_runs)
            same = torch.equal(timed(model, ids, n, True, device)[1], off_runs[0][1])
            rows.append(dict(B=B, n=n, on=on * 1000, off=off * 1000, same=same))
            print(f"batch={B:2d} n={n:3d}: on {on*1000:8.1f} | off {off*1000:8.1f} "
                  f"| {off/on:5.2f}x | 一致 {same}")

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))

    ax = axes[0]
    sub = [r for r in rows if r["B"] == 32]
    ax.plot([r["n"] for r in sub], [r["on"] for r in sub], "o-", color="#4C72B0",
            lw=1.8, ms=5, label="with KV cache")
    ax.plot([r["n"] for r in sub], [r["off"] for r in sub], "s-", color="#C44E52",
            lw=1.8, ms=5, label="without KV cache")
    ax.set_xlabel("generated tokens")
    ax.set_ylabel("wall-clock time (ms)")
    ax.set_title("batch = 32")
    ax.set_xticks(LENGTHS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    colors = ["#999999", "#DD8452", "#55A868", "#4C72B0"]
    for B, c in zip(BATCHES, colors):
        sub = [r for r in rows if r["B"] == B]
        ax.plot([r["n"] for r in sub], [r["off"] / r["on"] for r in sub], "o-",
                color=c, lw=1.6, ms=4, label=f"batch {B}")
    ax.axhline(1.0, ls="--", lw=0.9, color="gray")
    ax.set_xlabel("generated tokens")
    ax.set_ylabel("speedup (off / on)")
    ax.set_title("KV cache speedup")
    ax.set_xticks(LENGTHS)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"S3: KV cache on/off — 9.63M model, {device}, greedy decoding", fontsize=11)
    fig.tight_layout()
    out = ROOT / "figures" / "s3_cache.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160)
    fig.savefig(out.with_suffix(".pdf"))

    lines = [f"model: 9.63M (TinyStories) | device: {device} | prompt {base.size(1)} tokens",
             f"repeat: {REPEAT} (best of) | greedy decoding", ""]
    for B in BATCHES:
        lines.append(f"[batch={B}]")
        lines.append(f"{'tokens':>7} {'on (ms)':>10} {'off (ms)':>11} {'speedup':>9}")
        for r in rows:
            if r["B"] == B:
                lines.append(f"{r['n']:7d} {r['on']:10.1f} {r['off']:11.1f} "
                             f"{r['off']/r['on']:9.2f}x")
        lines.append("")
    (ROOT / "s3_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n已写入 {out} 与 s3_summary.txt")


if __name__ == "__main__":
    main()
