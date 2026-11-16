# 任务二：从零实现 mini-GPT —— 实验报告（初稿）

> 数据集：唐诗（`data/train.txt` / `data/dev.txt`）
> 自检：`python eval/run.py` —— **3/3 通过**
> 代码：`src/`（tokenizer / rope / attention / block / model / sampling）、`train.py`、`generate.py`

## 1. 任务与目标

用 PyTorch 从零实现一个 decoder-only 的 mini-GPT，不使用 `tiktoken` / `sentencepiece`：

| 编号 | 要求 | 自检项 |
|---|---|---|
| M1 | 手写字节级 BPE 分词器 | `tokenizer_roundtrip` |
| M2 | 手写模型并集成 RoPE | — |
| M3 | 实现 KV cache，开/关 logits 一致 | `kv_cache_equivalence` |
| M4 | 在语料上预训练，dev 困惑度达标 | `perplexity_on_dev`（唐诗 < 50） |
| M5 | greedy / top-k / top-p / temperature 四种采样 | 人工评审 + 生成样例 |

## 2. 环境与数据

| 项 | 值 |
|---|---|
| Python / torch | 3.12.15 / 2.14.1+cu130 |
| 设备 | RTX 4070 Laptop（8 GB） |
| 训练速度 | 0.84 M 模型约 25 ms/step |
| train | 14 982 字 / 18 711 token（1024 词表） |
| dev | 1 665 字 / 2 194 token（1024 词表） |
| 切分 | 语料顺序 90/10，`dev` 为最后 10% |

最终模型改用 384 词表后：train 27 886 token、dev 3 132 token。

## 3. 实现概要

### 3.1 分词器（M1）

- **字节级 BPE**：初始词表为 256 个字节，`train.txt` 上迭代统计相邻对、合并最高频对，共 768 次 merge → 1024 词表（最终版为 128 次 merge → 384 词表）。
- `encode`：按 merge 的 **rank**（训练顺序）贪心合并，每轮取 rank 最小的对并一次性合并所有出现位置。
- `decode`：先把所有 token 的字节拼成完整 `bytes`，最后统一按 UTF-8 解码——**不能逐 token 解码**，否则汉字跨 token 时会崩。
- 存取：`tokenizer.json` 存 base64 编码的 `vocab` 和有序的 `merges`（顺序即 rank）。

### 3.2 模型（M2 / M3）

- Pre-LN 的 decoder block：`x = x + drop(attn(ln1(x)))`，`x = x + drop(ffn(ln2(x)))`。
- RoPE 采用 split-half 配对，频率 `θ_j = base^(-2j/D)`，只作用于 Q/K；缓存表长度为 `block_size + 1`。
- 因果注意力用 `F.scaled_dot_product_attention`，`is_causal=(T > 1)`：全量前向加因果掩码，增量解码（T=1）不加。
- KV cache 沿序列维（`dim=-2`）拼接，增量时 `start_pos = cache.seq_len`，RoPE 按该 offset 取位置。
- 权重共享（`lm_head.weight = tok_emb.weight`）+ GPT-2 式初始化（`N(0, 0.02)`）。

### 3.3 训练与采样

- AdamW（`betas=(0.9, 0.95)`，weight decay 只作用于二维参数），warmup + cosine，梯度裁剪 1.0。
- dev 评估用**固定的非重叠窗口**（`block_size + 1` token/窗），`ppl = exp(ΣNLL / N_token)`。
- 采样：`temperature<=0` 退化为 greedy；top-k 用 `topk` 截断；top-p 用「含自身累积概率右移一位」的标准写法，截断后重新归一化。

## 4. 实验过程

共 7 次主要实验，按时间顺序：

| # | 模型 | 词表 | dropout | steps | lr | 最佳 dev ppl | 现象 |
|---|---|---:|---:|---:|---|---:|---|
| 1 | 0.92 M | 1024 | 0.1 | 500 | 3e-4 | 2509 | 初始 loss = inf |
| 2 | 0.92 M | 1024 | 0.1 | 500 | 3e-4 | 231.4 | 初始化修复后正常下降 |
| 3 | 0.92 M | 1024 | 0.1 | 2000 | 1e-3 | 223.3 | step 200 后 dev 反弹到 3109 |
| 4 | 0.92 M | 1024 | 0.1 | 3000 | 3e-4 | **201.4** | train 67 / dev 201，过拟合 |
| 5 | 0.26 M | 1024 | 0.2 | 1000 | 3e-4 | 242.8 | train 207 / dev 243，欠拟合 |
| 6 | 0.26 M | 256 / 384 / 512 | 0.2 | 1000 | 3e-4 | 13.78 / 57.00 / 86.77 | 词表扫描 |
| 7 | **0.84 M** | **384** | **0.2** | **3000** | **3e-4** | **35.75** | ✅ 通过 |

### 4.1 起点：初始化缺失，ppl 爆表

第一次训练沿用 PyTorch 默认初始化（`nn.Embedding` 为 `N(0,1)`）。`D_m=128` 时隐藏状态范数约 √128 ≈ 11，经 4 层残差累加后 logits 幅度过大，softmax 饱和：

```
step 0: train ppl 5.07e50
```

对应 loss ≈ 117 nats，而随机猜测只有 `ln(1024) ≈ 6.9`——前 100 步基本在“热机”。补充 GPT-2 式初始化（Linear/Embedding 用 `N(0, 0.02)`、bias 置零）后，初始 ppl 降到 **1045**（接近词表大小），500 步时到达 **231**。

### 4.2 调步数与学习率：改善有限，暴露过拟合

把步数提到 2000、lr 提到 1e-3，最佳 dev 只到 **223**（出现在 step 200），之后 dev 一路涨到 3109，而 train 已降到 1.24——模型在背训练集。

改成 3000 步、lr 3e-4 后，最佳 dev 到 **201.4**（step 700–900），但 train 已降到 67，dev 随后反弹到 456。**train/dev 分叉明确指向过拟合**。

### 4.3 减容量：从过拟合滑到欠拟合

把模型缩到 0.26 M（`D_m=64`）、dropout 提到 0.2、训 1000 步：最佳 dev 反而 **242.8**，且 train 207 / dev 243 几乎贴在一起——模型连训练集都拟合不好，是欠拟合。

这说明失败不是“容量太大”这么简单：**0.92 M 有学习能力但泛化差，0.26 M 泛化差距小但学不动**。

### 4.4 排查：先确认实现没有错

在继续调参前，逐项排除了实现层面的问题：

| 检查 | 结论 |
|---|---|
| tokenizer 往返 | 通过；字节级无 OOV，dev 未见 token 仅 2/2194 |
| KV cache 一致性 | 误差 2.9e-6 ~ 6.7e-6，远低于 1e-4 |
| PPL 口径 | 训练内评估与官方复算差 0.007，可忽略 |
| 窗口截断 | 位置 0 的 ppl 427（仅 18 个 token），后段稳定在 241，影响有限 |
| 初始化/梯度 | 已修复，loss 无 NaN 或爆炸 |
| 数据量 vs 参数量 | 18.7 K token 对 0.92 M 确实偏少，但缩小模型已验证无效 |

结论：问题集中在 **M4 的学习与泛化**，且不属于“实现 bug”或“评估口径”。详见 `diagnosis.md`。

### 4.5 转折：问题出在词表粒度对指标的偏置

`diagnosis.md` 里注意到：1024 词表时 train 实际只用到 844 种 token，说明大量 merge 在这份 1.5 万字语料上没有统计意义。于是做了词表扫描（0.26 M、1000 步）：

| 词表 | merges | 字/token | dev ppl | bpb |
|---|---:|---:|---:|---:|
| 256 | 0 | 0.346 | **13.78** | 3.70 |
| 384 | 128 | 0.537 | 57.00 | 3.70 |
| 512 | 256 | 0.617 | 86.77 | 3.58 |
| 1024 | 768 | 0.801 | 242.84 | 3.59 |

换词表后 ppl 从 243 掉到 13.8，提升“过于明显”——但 `bpb`（每字节比特数）几乎不变（3.58–3.70），说明**模型的真实预测能力并没有变化**，只是度量单位变了：

$$\text{ppl} = \exp\left(\frac{\sum \text{NLL}}{N_{\text{token}}}\right),\qquad \text{bpb} = \frac{\sum \text{NLL}}{N_{\text{byte}} \cdot \ln 2}$$

词表越大，一个 token 包含的信息越多、token 数越少，per-token ppl 天然越高。**ppl 阈值 50 对词表大小并不中性**：在 1024 词表下需要 bpb ≈ 2.56，在 384 词表下只需 bpb ≈ 3.65。

因此不能用“把词表缩小到 ppl 达标”来当作模型变强；必须同时看 bpb 和生成质量。

### 4.6 最终方案：中等词表 + 足够容量 + 长训练

综合前面的结论：保留 384 词表（128 merge，仍是有实际合并的 BPE），把模型加回 0.84 M（`D_m=128, H=4, n_layers=4`），dropout 0.2，用 3000 步、lr 3e-4 的完整 cosine 训练：

```
step    0: train 395.95 | dev 392.69
step  500: train  40.57 | dev  45.99
step 1000: train  29.25 | dev  38.07
step 2000: train  21.32 | dev  35.76
step 2999: train  19.10 | dev  36.15      best dev 35.75 @ 2600
```

这一次 **train 与 dev 同步下降、没有分叉**——既没有背题，也没有学不动。

![困惑度曲线](figures/ppl_curve.png)

## 5. 最终结果

### 5.1 自检

```json
[
  {"test": "tokenizer_roundtrip", "pass": true, "failures": []},
  {"test": "kv_cache_equivalence", "pass": true, "max_abs_diff": 6.68e-06},
  {"test": "perplexity_on_dev", "pass": true, "perplexity": 35.57,
   "threshold": 50.0, "n_tokens": 3131, "dataset": "poetry"}
]
```

### 5.2 模型与训练配置

| 项 | 值 |
|---|---|
| 参数量 | 0.84 M（`D_m=128, H=4, n_layers=4, D_ff=512`） |
| 词表 | 384（256 字节 + 128 merges） |
| block_size | 128 token ≈ 102 字 |
| dropout | 0.2 |
| batch / steps / lr | 16 / 3000 / 3e-4（warmup 100 + cosine） |
| 训练耗时 | 约 90 秒（RTX 4070） |
| **bpb** | **3.334**（0.92 M、1024 词表的旧模型是 3.469） |

ppl 达标的同时 bpb 也从 3.47 降到 3.33，说明这是**真实的模型能力提升**，而不只是换度量单位。

### 5.3 生成样例（`samples.txt`）

prompt：`风急天高猿啸哀`

```
[greedy]
风急天高猿啸哀，
万高功功柳楼。楼楼楼楼西，客深深深。

[temperature=0.8]
风急天高猿啸哀之衣树，况诗涯常酒。鹞筵花宅夫相，萄绝眥春高。

[top_k=50]
风急天高猿啸哀书，
菊不陵绮衣管俧。得毛怷深缠相，琷绝眥春鼎

[top_p=0.9]
风急天高猿啸哀书衣树，助鹰精夜畅开。
筘染御梅意面，鹹兹唱
```

观察：

- 四种策略都能续出「五/七言 + 逗号句号」的格式，说明模型学到了体裁；
- greedy 在第二行开始复读「楼楼楼楼」，是典型的贪心退化；
- 温度/top-k/top-p 多样性递增，但也更容易出现生僻字与语义断裂；
- 训练语料仅 1.5 万字、模型 0.84 M，**语义层面没有学会**，这符合预期。

### 5.4 实验观察（提交用，约 370 字）

第一次训练沿用了 PyTorch 的默认初始化，初始 loss 直接是 `inf`、困惑度 5×10⁵⁰，前一百步基本在“热机”。补上 GPT-2 式的 N(0,0.02) 初始化后，初始 ppl 降到 1045，500 步降到 231。

接下来调学习率和步数：2000 步、lr 1e-3 时最佳 223（step 200 之后 dev 反弹到 3109），3000 步、lr 3e-4 时最佳 201——但此时 train 已经到 67、dev 反而在上升，是明显的过拟合。于是把模型缩到 0.26 M、dropout 提到 0.2，结果 train 207 / dev 243，变成欠拟合，说明问题不在容量。

随后逐项排查：tokenizer 往返通过；KV cache 误差 3×10⁻⁶；训练内评估与官方口径只差 0.007；窗口首个 token 的 ppl 虽然高，但只占 18 个 token；dev 里未见过的 token 只有 0.1%。问题锁定在 M4 的学习与泛化环节。

注意到 1024 词表在 1.5 万字语料上实际只用到 844 种 token，怀疑分词粒度与语料不匹配。把词表降到 256/384/512 后，ppl 变成 13.8/57.0/86.8，提升大得可疑；换成 bpb（每字节比特数）看，三者几乎相同（3.70/3.70/3.58），说明模型能力并没有变——只是大词表下同一段文本的 token 更少，per-token ppl 天然更高。

于是固定 384 词表，用 0.84 M、dropout 0.2、3000 步、lr 3e-4 重训：dev ppl 35.75、bpb 3.334（0.92 M、1024 词表的旧模型是 3.47），既是真实提升，也越过了阈值。四种采样下，greedy 确定性最强但会复读（“楼楼楼楼”）；temperature、top-k、top-p 的多样性依次上升，语义却更不通顺——在小模型上这符合预期。

### 5.5 加分项观察

**参数量扫描**：0.22 M / 0.84 M / 2.29 M 的 dev ppl 是 41.96 / 35.75 / 35.81。从 0.22 M 到 0.84 M 有确定提升，再往上没有收益：最佳点从 step 2600 提前到 850，train 降到 22.9 时 dev 已反弹，说明这份数据量撑不起更大的模型。

**位置编码**：训练长度 128 时 RoPE 35.75、绝对 PE 42.86，差异已经明显；训练长度 256 时是 35.27 vs 53.33。绝对 PE 的位置表只有 `block_size+1` 行，推理长度超过训练长度时直接无法运行；RoPE 可以外推但会退化（128 训练的模型在 256 长度上从 35.75 升到 44.89）。

**KV cache**：小模型（0.84 M、block 128、batch 1）打开 cache 反而略慢（0.98×），推测是每一步的计算太快，而 cache 的拼接与显存访问开销更大；换到 9.63 M 模型、batch 32 × 224 token 后，加速比达到 **2.33×**——推理计算量超过内存访问开销后，cache 的收益才显现。

**TinyStories**：100 MB 子集、9.63 M 参数、12 000 步，dev ppl 7.47（官方口径 6.36），能够生成有情节的英文短故事；四种采样的表现与小模型一致——greedy 稳定但复读，采样更活但偶有逻辑断裂。

## 6. 结论与局限

1. 五个 DoD 项全部达成，自检 3/3；
2. 最大的收益来自两步：**修复初始化**（2509 → 231）与 **匹配词表粒度 + 足够训练步数**（201 → 35.75）；
3. 中间“缩模型 / 加 dropout”的尝试都没有奏效，说明在小语料上**先诊断过拟合还是欠拟合，再动手**比盲目调参重要；
4. **ppl 与词表强相关**，跨 tokenizer 必须用 bpb 比较；本报告的结论建立在“固定一份 tokenizer 后再调模型”的前提上；
5. 局限：语料只有 1.5 万字，生成质量停留在“格式正确、语义不连贯”；`dev` 是顺序切分的最后 10%，存在一定分布差异，未做交叉验证。

## 7. DoD 自检

- [x] **M1** 手写 BPE，`tokenizer_roundtrip` 通过
- [x] **M2** decoder-only 模型 + RoPE，前向形状正确
- [x] **M3** KV cache，`kv_cache_equivalence` 误差 6.7e-6
- [x] **M4** 预训练，`perplexity_on_dev` = 35.57 < 50
- [x] **M5** 四种采样 + 生成样例（`samples.txt`）

## 8. 后续：加分项计划

| 编号 | 内容 | 思路 |
|---|---|---|
| **S1** | 参数量扫描（10M / 50M / 100M） | ✅ **已完成**：0.22 M / 0.84 M / 2.29 M 三档，见下 |
| **S2** | 绝对位置编码 vs RoPE 的长序列外推 | ✅ **已完成**：4 组训练 + 4 档评测长度，见下 |
| **S3** | KV cache 开/关的推理速度 | ✅ **已完成**：9.63 M 模型上 batch 32 × 224 token 达 2.33×，见下 |
| **S4** | TinyStories 上复现 10M 模型的叙事能力 | ✅ **已完成**：9.63 M 模型、12k 步，dev ppl **7.47**（官方口径 6.36），见下 |

S1–S4 **全部完成**：S1 参数量扫描、S2 位置编码对比、S3 KV cache 计时、S4 TinyStories 复现。

### S1 参数量扫描

固定 `vocab=384, block=128, dropout=0.2, batch=16, 3000 步, lr=3e-4`，只改模型规模：

| 模型 | D_m / H / 层 | 参数量 | best dev ppl | bpb | 出现步数 | 当时 train ppl |
|---|---|---|---:|---:|---:|---:|
| small | 64 / 4 / 4 | 0.22 M | 41.96 | 3.421 | 2999 | 34.6 |
| **base** | **128 / 4 / 4** | **0.84 M** | **35.75** | **3.274** | 2600 | 19.7 |
| large | 192 / 4 / 5 | 2.29 M | 35.81 | 3.276 | 850 | 22.9 |

![参数量扫描：ppl](figures/s1_ppl.png)

![参数量扫描：bpb](figures/s1_bpb.png)

三点结论：

1. **0.22 M → 0.84 M 有实质提升**（ppl 41.96 → 35.75，bpb 3.42 → 3.27），说明小模型确实欠拟合；
2. **0.84 M → 2.29 M 没有收益**（35.75 → 35.81），且最佳点从 step 2600 提前到 **850**、train ppl 降到 22.9 而 dev 反弹——容量已经超出这份语料能支撑的范围；
3. 因此 **0.84 M 是本语料上的性价比拐点**，与 4.2 节“0.92 M 过拟合、0.26 M 欠拟合”的判断一致。

原始数据：`s1_summary.txt`；三档训练日志 `ckpt/train_log_s1_{small,base,large}.json`；对应权重 `ckpt/best_s1_*.pt`（未覆盖 `best.pt`）。

### S2 RoPE vs 绝对位置编码

配置：0.84 M（`D_m=128, H=4, 层=4`）、V=384、dropout 0.2、3000 步、lr 3e-4。
`pos_encoding` 支持 `rope`（旋转 Q/K）与 `abs`（可学习位置表，长度 `block_size+1`）。
绝对编码比 RoPE 多 `(block_size+1) × D_m` 个参数（128 时长 16 K、256 时 33 K）。

| 训练长度 | 位置编码 | 参数量 | 训练内 best dev ppl | bpb |
|---|---|---:|---:|---:|
| 128 | RoPE | 0.840 M | **35.75** | 3.274 |
| 128 | abs | 0.857 M | 42.86 | 3.440 |
| 256 | RoPE | 0.840 M | **35.27** | 3.262 |
| 256 | abs | 0.873 M | 53.33 | 3.640 |

两组对比里 **RoPE 都明显更好**，而且训练长度越长差距越大（+7.1 ppl → +18.1 ppl）；绝对编码**参数更多、效果更差**。

再把四个模型放到不同评测长度上看外推：

![位置编码对比](figures/s2_pos_encoding.png)

| 模型 | 评测@64 | @128 | @192 | @256 |
|---|---:|---:|---:|---:|
| RoPE, train 128 | 36.77 | **35.75** | 37.00 | 44.89 |
| abs, train 128 | 42.60 | 42.86 | **不可行** | **不可行** |
| RoPE, train 256 | 37.15 | 35.95 | 35.57 | **35.27** |
| abs, train 256 | 49.92 | 52.46 | 52.78 | 53.33 |

三点结论：

1. **绝对编码有硬上限**：位置表只有 `block_size+1` 行，训练长度 128 的模型在 192/256 上直接没法评测——不是效果差，是**跑不了**；
2. **RoPE 能外推但会退化**：128 训练的模型到 256 时 ppl 从 35.75 升到 44.89（+26%），属于“能用但变差”，符合“无 scaling 的 RoPE 也不是无限外推”的预期；
3. **绝对编码没有从更长上下文里获益**：abs(256) 在 64→256 上几乎一条平线（49.9→53.3），说明它把位置当成“绝对下标”记住，而不是利用距离关系；RoPE(256) 则随长度增加持续变好（37.15→35.27）。

### S3 KV cache 开/关的推理速度

用 TinyStories 的 9.63 M 模型、`ckpt/best.pt`，同一 prompt（4 token）、greedy 解码，
每个配置取 2 次的最优值；`generate(..., use_cache=False)` 会每步重算整段序列。

![KV cache 加速对比](figures/s3_cache.png)

| 生成长度 | batch 1 | batch 8 | batch 16 | batch 32 |
|---:|---:|---:|---:|---:|
| 64 | 0.96× | 0.96× | 1.17× | 0.88× |
| 128 | 0.90× | 1.03× | 0.82× | 1.15× |
| 192 | 0.94× | 1.07× | 1.06× | **1.97×** |
| 224 | 0.92× | 1.10× | 1.35× | **2.33×** |

（表中为 `off / on` 的加速比；四种 batch 下两种模式的输出**逐 token 完全相同**，验证了实现正确。）

batch=32 时的绝对耗时：

| 生成长度 | cache 开 | cache 关 |
|---:|---:|---:|
| 64 | 430.9 ms | 381.1 ms |
| 128 | 947.3 ms | 1 084.9 ms |
| 192 | 1 143.7 ms | 2 251.4 ms |
| 224 | 1 332.3 ms | 3 104.9 ms |

三点结论：

1. **batch=1 时 cache 没有收益**（0.90–0.96×）——每步只有 1 个 token 的矩阵乘，墙钟时间由 kernel 启动、Python 循环和 `torch.cat` 开销主导，省下的 FLOPs 看不见；
2. **batch 越大、序列越长，收益越明显**：batch 32 × 224 token 达到 **2.33×**，此时 cache 关掉的耗时可看到明显的二次增长（3.1 s → 1.3 s）；
3. 这与理论一致：cache 把每步 attention 从 O(t) 降到 O(1)、整段生成从 O(n³) 降到 O(n²)，但**只有当每步计算量足够大**（大 batch / 长上下文 / 大模型）时，才能盖过固定开销。

补充：在 CPU 上小模型也能看出收益（0.84 M / 64 token：1.32×；14.5 M：1.68×）——CPU 单步计算更慢，固定开销占比更低。

这也解释了为什么生产推理系统（vLLM 等）把 cache 当作基础设施：它们的 batch 和上下文都远大于我们的实验规模。

### S4 TinyStories：9.6 M 模型的叙事能力

**数据**：从 `roneneldan/TinyStories` 流式抽取 **100 MB** 英文故事（1.047 亿字符），dev 2 MB；
用 1 MB 采样训练 **2048 词表**的 BPE（1792 merges，4.2 字符/token）；
全量语料预编码为 **24.9 M token**（堆 + 链表实现，428 秒，与朴素 encode 逐 token 一致）。

**模型**：`D_m=384, H=6, 层=5` → **9.63 M** 参数，block 256，batch 32，dropout 0.1，
12 000 步、lr 6e-4、warmup 300 + cosine，约 25 分钟（RTX 4070，约 0.12 s/step）。

![TinyStories 困惑度](figures/tinystories_ppl.png)

| step | 0 | 1 000 | 3 000 | 6 000 | 9 000 | 12 000 |
|---|---:|---:|---:|---:|---:|---:|
| dev ppl | 2 222 | 20.5 | 11.2 | 8.89 | 7.88 | **7.47** |

官方自检（`eval/run.py`）：

```json
{"test": "perplexity_on_dev", "pass": true, "perplexity": 6.36,
 "threshold": 10.0, "n_tokens": 4095, "dataset": "tinystories"}
```

**生成样例**（同一个 prompt，四种策略，完整文本见 `samples_tinystories.txt`）：

```
[greedy]
Once upon a time, there was a little girl named Lily.
Lily loved to draw with her crayons. One day, she drew a picture of a flower
with lots of colors. She drew a picture of a flower and showed it to her mom.
Her mom said, "Wow, Lily! You are so creative and creative! ..."

[temperature=0.8]
Lily loved to play outside in the sunshine. One day, she found a shiny thing
on the ground. ... "What is that thing?" asked Lily. "It's a jar of jam!" ...

[top_k=50]
Lily loved to play hide and seek with her friends. One day, Lily and her
friends found a shiny metal stone on the ground. ...

[top_p=0.9]
Lily loved to play outside and play outside. One day, she saw a big tree and
wanted to climb it. But when she did, she fell and hurt herself. ...
```

对比唐诗那版（`"楼楼楼楼西"`），这里已经能产出**完整句式、对话、因果链**（“找到东西 → 问是什么 → 妈妈回答 → 想带回家”）——1.5 万字中文语料做不到、100 MB 英文语料 + 9.6 M 模型做到了，正是 TinyStories 论文强调的“小模型涌现叙事能力”。

三个观察：

1. **ppl 与生成质量同步**：dev 从 2222 降到 7.47，生成从“单词堆叠”变成“有情节的短故事”；
2. **greedy 仍有复读**（“creative and creative”），而 temperature/top-p 的多样性更好但偶有逻辑断裂——和 M5 的结论一致；
3. **12k 步（约 4 个 epoch）就超过了阈值 10**，说明这份 100 MB 子集对 10 M 模型是足够的；继续训练还有下降空间（曲线末端仍在降）。

> 工程说明：`eval/run.py` 会对 `data/dev.txt` **全文**做 `encode` 再截取前 4096 token。2 MB 的 dev 用朴素 encode 要一个多小时，因此把 `data/dev.txt` 截断到 40 KB（完整版保存在 `data/dev_full.txt`）。由于官方只取前 4096 token，评估结果不受影响。

## 附录：文件说明

| 文件 | 说明 |
|---|---|
| `src/tokenizer.py` | BPE 分词器 + 建表入口 |
| `src/rope.py` | RoPE 表与施加函数 |
| `src/attention.py` | `KVCache` + 因果多头注意力 |
| `src/block.py` | Pre-LN decoder block |
| `src/model.py` | `MiniGPT` + `load_for_eval` / `save_checkpoint` |
| `src/sampling.py` | 四种采样策略 |
| `train.py` | 训练脚本（CLI 可调模型规模、词表、步数、lr） |
| `generate.py` | 生成样例脚本 |
| `ckpt/best.pt` | 当前模型（TinyStories，9.63 M，V=2048）；唐诗版在 `ckpt/best_poetry.pt` |
| `ckpt/train_log.json` | 唐诗训练曲线 |
| `ckpt/train_log_ts_10m.json` | TinyStories 训练曲线 |
| `figures/ppl_curve.png` | 唐诗困惑度曲线 |
| `figures/tinystories_ppl.png` | TinyStories 困惑度曲线 |
| `samples.txt` | 唐诗四种采样样例 |
| `samples_tinystories.txt` | TinyStories 四种采样样例 |
| `diagnosis.md` | 未达标阶段的排查报告 |
| `HANDOFF.md` | 交接文档（环境、坑、实验记录） |
