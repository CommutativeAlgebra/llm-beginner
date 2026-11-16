"""把语料预编码成 .npy（堆 + 链表实现，比 BPETokenizer.encode 快约两个数量级）。

朴素 encode 是 O(n·m)：100 MB 语料要一个多小时；这里每段用最小堆按 rank 贪心合并，
只在合并处更新邻居，复杂度 O(n log n)，100 MB 约 2 分钟。

产物：
    data/train_ids.npy / data/dev_ids.npy   (int16，vocab < 32768 时安全)

用法：
    python data/encode_corpus.py
    python data/encode_corpus.py --tok ckpt/tokenizer_2048.json
"""
import argparse
import heapq
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.tokenizer import BPETokenizer


def encode_fast(text: str, merges, rank) -> list[int]:
    """与 BPETokenizer.encode 语义一致：每轮取 rank 最小的相邻对并全量合并。"""
    ids = list(text.encode("utf-8"))
    n = len(ids)
    if n < 2:
        return ids
    val = ids[:]
    nxt = list(range(1, n)) + [-1]
    prv = [-1] + list(range(0, n - 1))
    alive = [True] * n

    heap = []
    for i in range(n - 1):
        r = rank.get((val[i], val[i + 1]))
        if r is not None:
            heap.append((r, i))
    heapq.heapify(heap)

    while heap:
        r, i = heapq.heappop(heap)
        j = nxt[i]
        if not alive[i] or j == -1 or not alive[j]:
            continue
        pair = (val[i], val[j])
        if rank.get(pair) != r:      # 过期条目
            continue
        val[i] = merges[pair]
        alive[j] = False
        k = nxt[j]
        nxt[i] = k
        if k != -1:
            prv[k] = i
        p = prv[i]
        if p != -1:
            rr = rank.get((val[p], val[i]))
            if rr is not None:
                heapq.heappush(heap, (rr, p))
        if k != -1:
            rr = rank.get((val[i], val[k]))
            if rr is not None:
                heapq.heappush(heap, (rr, i))

    out, i = [], 0
    while i != -1:
        out.append(val[i])
        i = nxt[i]
    return out


def split_chunks(text: str, chunk_chars: int):
    """按故事边界切块，避免把单词拦腰截断。"""
    stories = text.split("\n\n")
    buf, size = [], 0
    for s in stories:
        buf.append(s)
        size += len(s) + 2
        if size >= chunk_chars:
            yield "\n\n".join(buf)
            buf, size = [], 0
    if buf:
        yield "\n\n".join(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=str(ROOT / "ckpt" / "tokenizer_2048.json"))
    ap.add_argument("--split", default="train", choices=["train", "dev"])
    ap.add_argument("--chunk_chars", type=int, default=1_000_000)
    args = ap.parse_args()

    tok = BPETokenizer.from_pretrained(args.tok)
    merges, rank = tok.merges, tok.rank
    src = ROOT / "data" / f"{args.split}.txt"
    out = ROOT / "data" / f"{args.split}_ids.npy"

    text = src.read_text(encoding="utf-8")
    print(f"{src.name}: {len(text)/1e6:.1f} M 字符 | vocab={tok.vocab_size}", flush=True)

    pieces, t0, total_chunks = [], time.time(), 0
    for chunk in split_chunks(text, args.chunk_chars):
        pieces.append(np.asarray(encode_fast(chunk, merges, rank), dtype=np.int16))
        total_chunks += 1
        if total_chunks % 20 == 0:
            done = sum(len(p) for p in pieces)
            print(f"  {total_chunks} chunks | {done/1e6:.1f} M tokens | "
                  f"{time.time()-t0:.0f}s", flush=True)
    ids = np.concatenate(pieces)
    np.save(out, ids)
    print(f"tokens: {len(ids):,} | 压缩 {len(text)/len(ids):.2f} 字符/token | "
          f"{time.time()-t0:.0f}s | -> {out.name} ({out.stat().st_size/1024/1024:.1f} MB)")

    # 抽样比对朴素实现，确保语义一致
    sample, pos = text[:3000], 0
    naive = tok.encode(sample)
    fast = encode_fast(sample, merges, rank)
    print("与朴素 encode 一致:", naive == fast)


if __name__ == "__main__":
    main()
