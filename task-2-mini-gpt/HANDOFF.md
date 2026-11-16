# HANDOFF — 任务二 mini-GPT

> 交接文档：当前实现状态、踩过的坑、实验数据、下一步计划。
> 最后更新：2026-11-13

## 1. 任务目标

从零实现 decoder-only mini-GPT，不依赖 `tiktoken` / `sentencepiece`：

| 项 | 要求 |
|---|---|
| **M1** | 手写字节级 BPE，`tokenizer_roundtrip` 通过 |
| **M2** | 手写模型 + RoPE，前向形状正确 |
| **M3** | KV cache，`kv_cache_equivalence` 误差 < 1e-4 |
| **M4** | 预训练，`perplexity_on_dev` < 50（唐诗档） |
| **M5** | greedy / top-k / top-p / temperature 四种采样 + 生成样例 |

自检入口：`python eval/run.py`（结果写入 `eval/result.json`）。

## 2. 当前状态：**3/3 全部通过** ✅

仓库默认（`ckpt/best.pt` + `ckpt/tokenizer.json`）是**唐诗版**，先跑
`python data/download.py --dataset poetry`，再 `python eval/run.py`：

```
[通过] tokenizer_roundtrip
[通过] kv_cache_equivalence    max_abs_diff = 6.68e-06
[通过] perplexity_on_dev       perplexity = 35.57  (threshold 50)
```

| DoD | 唐诗（主报告） | TinyStories（S4） |
|---|---|---|
| M1 BPE | ✅ 384 词表 | ✅ 2048 词表 |
| M2 模型 + RoPE | ✅ 0.84 M | ✅ 9.63 M |
| M3 KV cache | ✅ 6.7e-6 | ✅ 5.8e-6 |
| M4 预训练 | ✅ ppl 35.57 / 阈值 50 | ✅ ppl **6.36** / 阈值 10 |
| M5 采样 | ✅ `samples.txt` | ✅ `samples_tinystories.txt` |

**TinyStories 版（S4）另存**：`ckpt/best_ts_10m.pt` + `ckpt/tokenizer_2048.json`，配套
`samples_tinystories.txt`、`figures/tinystories_ppl.png`、`ckpt/train_log_ts_10m.json`。
换数据集时同步换 `data/`、`ckpt/best.pt`、`ckpt/tokenizer.json` 三者。

TinyStories 版：`D_m=384, H=6, 层=5`（9.63 M）、vocab 2048、block 256、batch 32、
12 000 步、lr 6e-4，约 25 分钟（RTX 4070，约 0.12 s/step），dev ppl 7.47（训练内口径）。

## 3. 环境

| 项 | 值 |
|---|---|
| 解释器 | `C:\Users\13402\Desktop\LLM-Beginner\.venv\Scripts\python.exe` |
| Python | 3.12.15 |
| torch | 2.14.1+cu130，CUDA 可用 |
| GPU | RTX 4070 Laptop 8 GB |
| 训练速度 | 0.84 M 模型 GPU ≈ 25 ms/step |

`.venv` 是基于 conda 环境 `pytorch-2.14.1-gpu` 的 `--system-site-packages` 虚拟环境，
不需要重新 `pip install`。

## 4. 数据与词表

`data/` 由 `python data/download.py --dataset poetry`（或 `tinystories`）生成，不入库。

| 项 | 唐诗（384 词表） | TinyStories（2048 词表） |
|---|---|---|
| 语料 | 1.5 万字 | 1.047 亿字符 / 100 MB |
| train token | 27 886 | **24 911 351** |
| dev token | 3 132 | 494 824（`dev.txt` 截到 40 KB 供自检） |
| 压缩率 | 0.54 字/token | 4.2 字符/token |
| 预编码 | 无（直接 encode） | `data/train_ids.npy` / `dev_ids.npy`（int16） |

TinyStories 相关脚本：

- `data/download_tinystories_subset.py`：流式下载并按 MB 截取（43 秒出 100 MB）；
- `data/encode_corpus.py`：堆 + 链表编码器，100 MB 语料 428 秒（朴素 encode 要 1 小时+）；
- `train.py --ids`：直接读 `.npy`，跳过 encode。

语料：唐诗，`data/train.txt` / `data/dev.txt`（顺序 90/10）。

## 5. 文件职责

| 文件 | 内容 |
|---|---|
| `src/config.py` | `MiniGPTConfig` dataclass |
| `src/tokenizer.py` | `BPETokenizer` + `build_tokenizer` + `__main__` 建词表 |
| `src/rope.py` | `build_rope_cache` / `apply_rope`（split-half，支持 offset） |
| `src/attention.py` | `KVCache` + `CausalMultiHeadAttention` |
| `src/block.py` | Pre-LN `TransformerBlock` |
| `src/model.py` | `MiniGPT`（`_init_weights`、`block_size`、`generate`）+ 存取函数 |
| `src/sampling.py` | `sample(logits, temperature, top_k, top_p)` |
| `train.py` | 训练脚本（CLI 可调规模/词表/步数/lr） |
| `generate.py` | 生成样例（四组策略，写 `samples.txt`） |
| `eval/run.py` | 官方自检，**不要修改** |
| `report.md` | **实验报告初稿** |
| `diagnosis.md` | 未达标阶段的排查记录 |
| `figures/ppl_curve.png` | 困惑度曲线（含 lr 曲线） |

`ckpt/` 内容：

```
best.pt                唐诗模型（0.84M / V=384，ppl 35.57，自检默认）
tokenizer.json         384 词表（与 best.pt 配套）
train_log.json         唐诗训练曲线（61 个点）
best_ts_10m.pt         TinyStories 模型（9.63M / V=2048，S4）
tokenizer_2048.json    2048 词表（与 best_ts_10m.pt 配套）
train_log_ts_10m.json  TinyStories 训练曲线
```

## 6. 实验记录

| # | 模型 | 词表 | dropout | steps | lr | 最佳 dev ppl | 现象 |
|---|---|---:|---:|---:|---|---:|---|
| 1 | 0.92 M | 1024 | 0.1 | 500 | 3e-4 | 2509 | 初始 loss = inf（无初始化） |
| 2 | 0.92 M | 1024 | 0.1 | 500 | 3e-4 | 231.4 | 加 `_init_weights` 后正常 |
| 3 | 0.92 M | 1024 | 0.1 | 2000 | 1e-3 | 223.3 | step 200 后过拟合到 3109 |
| 4 | 0.92 M | 1024 | 0.1 | 3000 | 3e-4 | 201.4 | train 67 / dev 201，过拟合 |
| 5 | 0.26 M | 1024 | 0.2 | 1000 | 3e-4 | 242.8 | train 207 / dev 243，欠拟合 |
| 6 | 0.26 M | 256/384/512 | 0.2 | 1000 | 3e-4 | 13.78 / 57.00 / 86.77 | 词表扫描，bpb 几乎不变 |
| 7 | **0.84 M** | **384** | **0.2** | **3000** | **3e-4** | **35.75** | ✅ train 19 / dev 36，同步下降 |

参考基线（1024 词表）：unigram ppl 497、bigram ppl 427。

### 核心结论

1. **初始化**是第一大坑：没有 `_init_weights` 时初始 loss 直接 `inf`；
2. 0.92 M + 1024 词表**严重过拟合**，0.26 M **欠拟合**，单纯调容量或步数都到不了 50；
3. ppl 与词表强相关：同一模型换 256 词表能到 13.8、换 1024 是 243，而 **bpb 几乎不变**；
4. 最终方案是「中等词表（384）+ 足够容量（0.84 M）+ 3000 步完整 cosine」，
   ppl 35.75、bpb 从 3.47 降到 **3.334**，是真提升而非只换单位。

## 7. 已修复的坑（不要回退）

1. **RoPE cache 长度必须是 `block_size + 1`**
   `eval/run.py` 按 `block + 1` 个 token 切窗，表短一个位置会报
   `The size of tensor a (129) must match the size of tensor b (128)`。

2. **必须有 `_init_weights`（std=0.02）**，否则初始 loss 为 `inf`。

3. **`decode` 要兼容 tensor，并容错被截断的半个汉字**
   ```python
   if hasattr(ids, "tolist"): ids = ids.tolist()
   data = b"".join(self.vocab[i] for i in ids)
   try:    return data.decode("utf-8")
   except UnicodeDecodeError: return data.decode("utf-8", errors="ignore")
   ```
   生成到 `max_new_tokens` 时末尾可能只有 2 个字节，不容错会直接崩。

4. **`model.forward` 仅 `return_cache=True` 时创建 cache**；`attention` 只在
   `kv_cache is not None` 时 update。

5. **`train.py`**：lr 每步写入所有 `param_groups`；`save_checkpoint` 用位置参数；
   `cfg.vocab_size` 取自 tokenizer；`train_log.json` 在循环外写一次；有 `main()` 入口。

6. **`tokenizer_path` 存绝对路径**，相对路径会随 cwd 失效。

7. **`generate.py`**：`torch.tensor`（小写）而非 `torch.Tensor`（float32）；
   `decode(ids[0])` 而非 `decode(ids)`；策略键名用 `top_k` / `top_p`。

## 8. 下一步：加分项

| 编号 | 内容 | 现状 |
|---|---|---|
| **S1** | 参数量扫描 | ✅ 已完成：0.22 M → 41.96、0.84 M → 35.75、2.29 M → 35.81（更早过拟合）。拐点在 0.84 M；图 `figures/s1_ppl.png`、`figures/s1_bpb.png`，数据 `s1_summary.txt` |
| **S2** | 绝对位置编码 vs RoPE 的长序列外推 | ✅ 已完成：RoPE 在 128/256 训练长度下都更好（35.75 vs 42.86；35.27 vs 53.33）；abs(128) 在 192+ 直接越界。开关 `--pos rope|abs`，图 `figures/s2_pos_encoding.png`，数据 `s2_summary.txt` |
| **S3** | KV cache 开/关的推理速度对比 | ✅ 已完成（9.63 M / TinyStories）：batch 1 无收益（0.9×），batch 32 × 224 token 达 **2.33×**；输出逐 token 一致。图 `figures/s3_cache.png`，数据 `s3_summary.txt`，脚本 `bench_cache.py` |
| **S4** | TinyStories 复现 10 M 模型叙事能力 | ✅ 已完成：100 MB 子集 + 2048 词表 + 9.63 M 模型，12k 步，dev ppl **7.47**（官方 6.36 < 10），已能生成有情节的英文小故事。图 `figures/tinystories_ppl.png`，样例 `samples_tinystories.txt` |

S3 的开关用法（已实现）：`model.generate(ids, n, temperature=0.0, use_cache=False)`；
基准脚本 `bench_cache.py`，产物 `cache_compare.txt`、`figures/cache_bench.png`（初步版）。

## 9. 常用命令

```powershell
# 都在 task-2-mini-gpt/ 下执行

# 自检（默认唐诗版，阈值 50）
..\.venv\Scripts\python.exe eval\run.py

# TinyStories 训练（12000 步，约 25 分钟）
..\.venv\Scripts\python.exe train.py --tokenizer .\ckpt\tokenizer_2048.json --ids `
    --D_m 384 --H 6 --n_layers 5 --block_size 256 --dropout 0.1 `
    --batch-size 32 --steps 12000 --lr 6e-4 --warmup 300 --eval_every 500 `
    --max_train_windows 200 --max_dev_windows 600 --tag ts_10m

# 唐诗训练（3000 步，约 90 秒；先跑 python data/download.py --dataset poetry）
..\.venv\Scripts\python.exe train.py --tokenizer .\ckpt\tokenizer.json `
    --D_m 128 --H 4 --n_layers 4 --dropout 0.2 --steps 3000 --lr 3e-4

# 生成样例（四组策略）
..\.venv\Scripts\python.exe generate.py --prompt "Once upon a time, there was a little girl." `
    --out samples_tinystories.txt

# 数据准备（TinyStories）
..\.venv\Scripts\python.exe data\download_tinystories_subset.py --train_mb 100
..\.venv\Scripts\python.exe data\encode_corpus.py --split train
..\.venv\Scripts\python.exe data\encode_corpus.py --split dev
```

## 10. 不要做的事

- **不要修改 `eval/run.py`**：它是评分口径。
- **不要单独替换 `tokenizer.json`**：必须与模型一起换（词表大小决定 embedding 行数）。
- **不要用 ppl 横向比较不同词表的模型**：用 bpb。
- **不要把 `ckpt/` 提交到 git**：`.gitignore` 已排除。

## 11. 报告素材

| 素材 | 唐诗 | TinyStories（S4） |
|---|---|---|
| 自检结果 | ✅ `eval/result.json` | 训练曲线 `ckpt/train_log_ts_10m.json` |
| 困惑度曲线 | ✅ `figures/ppl_curve.png` | ✅ `figures/tinystories_ppl.png` |
| 生成样例 | ✅ `samples.txt` | ✅ `samples_tinystories.txt` |
| 加分项图 | ✅ S1 两张、S2 一张、S3 一张 | ✅ `figures/s3_cache.png`（batch 32） |
| 实验观察 | ✅ `observation.md`（约 370 字，提交用）+ `report.md` §5.4–5.5 | ✅ 同左，加分项观察合并在同一文件 |

## 12. 当前 `data/` 与 `ckpt/` 的对应关系

```
ckpt/best.pt          唐诗 0.84M（默认，自检用）    ckpt/tokenizer.json        384 词表
ckpt/best_ts_10m.pt   TinyStories 9.63M（S4）       ckpt/tokenizer_2048.json   2048 词表
```

**切换语料前先确认这三组文件是配套的**，混用会导致 embedding 尺寸不匹配或 ppl 口径错乱。
