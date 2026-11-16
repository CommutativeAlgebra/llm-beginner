"""下载 TinyStories 的文本子集（默认 100 MB），生成 train.txt / dev.txt。

与官方 download.py 的区别：用 streaming 边下边写，不落 2 GB 的 parquet，
只保留需要的部分。

用法：
    python data/download_tinystories_subset.py                 # 100 MB train + 2 MB dev
    python data/download_tinystories_subset.py --train_mb 50
    set HF_ENDPOINT=https://hf-mirror.com                       # 下载慢时
"""
import argparse
import json
import time
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).parent


def dump(split, out_path, limit_bytes, label):
    written = 0
    t0 = time.time()
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in split:
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            chunk = text + "\n\n"
            f.write(chunk)
            written += len(chunk.encode("utf-8"))
            if written >= limit_bytes:
                break
    print(f"{label}: {written/1024/1024:.1f} MB -> {out_path.name} "
          f"({time.time()-t0:.0f}s)", flush=True)
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_mb", type=float, default=100.0)
    ap.add_argument("--dev_mb", type=float, default=2.0)
    args = ap.parse_args()

    print("streaming roneneldan/TinyStories ...", flush=True)
    train_ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    dump(train_ds, DATA / "train.txt", int(args.train_mb * 1024**2), "train")

    val_ds = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
    dump(val_ds, DATA / "dev.txt", int(args.dev_mb * 1024**2), "dev")

    info = {"dataset": "tinystories", "train": "train.txt", "dev": "dev.txt",
            "ppl_threshold": 10,
            "note": "100MB subset, streamed from roneneldan/TinyStories"}
    (DATA / "dataset_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("dataset_info.json 已写入（ppl_threshold=10）")

    for name in ("train.txt", "dev.txt"):
        p = DATA / name
        n_chars = len(p.read_text(encoding="utf-8"))
        print(f"  {name}: {p.stat().st_size/1024/1024:.1f} MB, {n_chars/1e6:.2f} M 字符")


if __name__ == "__main__":
    main()
