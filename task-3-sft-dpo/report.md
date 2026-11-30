# 任务三：指令微调与偏好对齐 —— 实验报告（必做项）

> 在 Qwen2.5-0.5B 上手写 LoRA，跑通 SFT（MOSS-003-sft）+ DPO（DPO-En-Zh-20k）两阶段对齐。
> **M1–M4 全部完成，自检 3/3 通过。** 加分项（S1–S5）尚未开展，见 §7。
> 本报告只覆盖必做项；生成样例全文见 `runs/compare.md`。

---

## 1. 任务与目标

| DoD | 要求 | 本文对应 |
|---|---|---|
| **M1** | 手写 LoRA 低秩注入，可训参数占比 < 5% | §3.1、§4.1、§4.2 |
| **M2** | Qwen chat template + loss masking，`-100` 占比 20%–90% | §3.2 |
| **M3** | 用 MOSS-003-sft 跑 SFT，产出 `ckpt/sft/` | §5.1、§5.2 |
| **M4** | 在 SFT 上跑 DPO，产出 `ckpt/dpo/` + base/SFT/DPO 对比 | §5.3–§5.5、§6.3 |

一句话结论：**两阶段都训起来了，DPO 的 `reward margin` 从 0.007 涨到 0.906、`chosen 胜率` 从 0.50 涨到 0.81，回答明显更结构化；但 48 条回答里**没有一条以 `<|im_end|>` 结尾**——它学到的结束信号被「冻结的输出层 + 2,235 个近乎相同的词表项」摊薄了，实际靠 `<|endoftext|>` 收尾（换 top-p=0.9 采样也无效，见 §5.7），且对 prompt 里的长度约束基本无响应。** 针对停止符的对照实验（只训练 896 维的「`<|im_end|>` 输出行偏置」）把留出集的结束符命中率从 **0/60 提到 52/60**，正文误命中仅 0.078%，见 §5.8。

---

## 2. 环境与数据

| 项 | 值 |
|---|---|
| 解释器 | `.venv\Scripts\python.exe`（Python 3.12.15） |
| torch | 2.14.1+cu130，CUDA 可用 |
| transformers | 5.22.1 |
| GPU | RTX 4070 Laptop，8.59 GB |
| 基座 | Qwen2.5-0.5B：**494,032,768** 参数（0.494 B），hidden 896，24 层，14 头 / **2 个 KV 头**，head_dim 64，vocab 151,936，bf16，tied embedding |

| 数据 | 规模 | 说明 |
|---|---|---|
| MOSS-003-sft-no-tools | 11.21 GB / **1,074,551 条** | 原生格式 `chat.turn_N.{Human, MOSS}`，**按 category 分块排序** |
| DPO-En-Zh-20k（中文） | 9,999 条 | `{conversations, chosen, rejected}`，JSON 数组 |
| DPO-En-Zh-20k（英文） | 9,998 条 | 本次未用 |

两个数据侧的坑（都已在 `src/data.py` 处理）：

1. **MOSS 是 category 分块排序的**——前 99k 行全是 `Brainstorming`。直接 `head -20000` 会训出只会头脑风暴的模型，必须跨全文件 `stride` 抽样。实测 stride=1000 抽样 202 条能覆盖 8 个类别。
2. **DPO 只有约 91% 的样本能过 `max_len=768`**（8,930/9,999），且 `chosen == rejected` 的 16 条脏数据要过滤。

---

## 3. 实现概要

### 3.1 LoRA（M1）

`src/lora.py` 用 `nn.Linear(bias=False)` 承载低秩分支（PEFT/loralib 的做法），而不是裸 `nn.Parameter`：

```
y = W·x + scaling · B(A·x)          scaling = alpha / r
A: nn.Linear(in_features → r)       B: nn.Linear(r → out_features)
```

| 项 | 实现 |
|---|---|
| 注入 | 遍历 `named_modules()`，对 `isinstance(mod, nn.Linear) and name.split(".")[-1] in targets` 的层，用 `setattr(parent, child, LoRALinear(...))` 原地替换 |
| 冻结 | 注入**之前**先把全模型 `requires_grad_(False)`，新建的 A/B 天然可训 |
| 注入量 | 24 层 × (q_proj, v_proj) = **48 个矩阵 / 96 个张量** |
| 可训参数 | **540,672 / 494,573,440 = 0.109%** |
| 初始化恒等性 | B 全零 → 第 0 步输出与 base **逐位相同**（实测 `max|Δ| = 0.0`） |
| merge | `W += scaling · (B.weight @ A.weight)`，fp32 下合并前后 `max|Δy| = 7.7e-5`，并把模块换回原 `nn.Linear`（0 残留） |

⚠️ 一个容易忽略的细节：**q_proj 和 v_proj 的 out 维不同**。q_proj 是 (896, 896)，v_proj 是 **(128, 896)**（GQA 只有 2 个 KV 头 → 2×64=128）。所以 `LoRALinear` 里不能假设 out == hidden_size，B 的形状必须从 `base.out_features` 读。

### 3.2 chat template 与 loss masking（M2）

`src/chat.py`：

- `format_messages` 按 Qwen2.5 官方 Jinja 逐字节还原，和 `tokenizer.apply_chat_template` 三种用法（无 system / 带 system / `add_generation_prompt=True`）**逐字相同**。
- 无 system 消息时补 `"You are a helpful assistant."`（不是 Qwen1 那句 "created by Alibaba Cloud"）。
- `build_labels` 走**纯 id 走查**，不依赖 tokenizer：按 `151644`(`<|im_start|>`) 切段，看紧随的 role 是否 `77091`(assistant)，再复制到 `151645`(`<|im_end|>`) 之前。
- 前缀 `<|im_start|>assistant\n` 一律 `-100`（否则模型会学着复读控制符）；**结尾的 `<|im_end|>` 参与 loss**（让模型学「何时停」）。
- 交叉校验：找到的 assistant 段数必须等于 `messages` 里的 assistant 条数——内容里若混入字面控制符，段会被切碎，这个断言能抓到。

实测 mask 比例：

| 场景 | 保留 token | `-100` 占比 |
|---|---:|---:|
| 自检 mock（56 token，两轮短对话） | 20 | **0.643** ✅ |
| 同上但含结尾 `<|im_end|>` | 22 | 0.607 |
| **真实 MOSS 单轮样本**（中位 294 token） | — | **约 7.9%** |

真实数据的 `-100` 只占 8%——因为 MOSS 的回答很长，90% 以上都是要训的 token。**这一点很重要：自检的 0.643 不代表真实分布，不能拿 0.2–0.9 去过滤真实数据。**

### 3.3 训练脚本

`train_sft.py` / `train_dpo.py` 各自实现 Dataset + `collate_fn`，共同点：

- tokenize 在 `__getitem__` 里做（`max_len` 截断必须在 `build_labels` **之后**，否则最后一段找不到配对的 `<|im_end|>` 会触发段数校验）
- collate 只负责 pad：`input_ids` 填 `pad_token_id`、**`labels` 填 `-100`**、`attention_mask` 填 0/1
- 支持 `--save_every`，中途落盘时先写 `.tmp` 再 `replace`，中断不会留下半个文件
- 日志写 `runs/sft_log.json` / `runs/dpo_log.json`（每个 optimizer step 一条）

---

## 4. 参数选取

### 4.1 LoRA 的超参

| 参数 | 取值 | 理由 |
|---|---|---|
| `target_modules` | `q_proj, v_proj` | LoRA 论文的默认；参数预算最省（0.109%）。实测 v_proj 单挂只用 0.04%，全挂 q/k/v/o 是 0.219%，都在阈值内 |
| `r` | 8 | 0.5B 模型 + 3 万样本，8 足够；S2 的 rank 消融留待后续 |
| `alpha` | 16 | 与 r 成 2:1（PEFT 常见口味），`scaling = 2.0` |
| `dropout` | 0.05 | 加在 **LoRA 分支的输入 x** 上（loralib/PEFT 的做法）。若丢在 r=8 的瓶颈上，扰动会大一倍（实测 1.09e-1 vs 2.23e-1） |

**`r` 与 `alpha` 必须成组考虑**：`scaling = alpha/r` 直接乘在低秩分支上，等效于缩放学习率。做 rank 消融时固定 `alpha = 2r` 才能保证只有秩在变。

### 4.2 LoRA 的初始化：为什么没用 `kaiming_uniform_`

标准做法是 `nn.init.kaiming_uniform_(A, a=math.sqrt(5))`，但当 A 存成 `(in, r)` 时这个调用会出错——**PyTorch 的 `fan_in` 取 `tensor.size(1)`**：

| A 的布局 | PyTorch 认为的 fan_in | 实际 bound |
|---|---:|---:|
| `(in, r) = (896, 8)` | **8** | `1/√8 = 0.354` |
| `(r, in) = (8, 896)`（loralib/PEFT） | 896 | `1/√896 = 0.033` |

同样的代码，两种布局差 **10.6 倍**。本次的 A 是 `nn.Linear(in, r).weight`，形状 `(r, in)`，恰好和 loralib 一致（不会踩坑），但为了**让初始化与布局无关**，最终没有调用 `kaiming_uniform_`，而是显式按真正的输入维做 LeCun 均匀分布：

```python
a = 1.0 / math.sqrt(base.in_features)          # ≈ 0.0334
nn.init.uniform_(self.lora_A.weight, -a, a)    # 实测 std 0.0193
nn.init.zeros_(self.lora_B.weight)
```

这一版的语义是明确的：「按输入维做 LeCun 均匀」，换成 `(in, r)` 布局也不会变。它和 `kaiming_uniform_(a=√5)` 在 `(r,in)` 布局下**逐位等价**（实测极值差 1.5e-6，纯采样噪声）。

### 4.3 SFT 的参数

| 参数 | 取值 | 理由 |
|---|---|---|
| 数据量 | `--limit 5000` 对话 → **28,941 个单轮样本** | 全量 107 万条在 8 GB 卡上要几十小时 |
| **拆单轮** | 每条对话拆成 `{user_i, assistant_i}` | **整条对话中位 1,808 token，93% 超过 1024**；拆单轮后中位降到 **294 token**，`max_len=768` 能覆盖 100%，且样本数 ×5.9 |
| `max_len` | 768 | 拆单轮后 100% 覆盖；截断只在超长样本上发生 |
| `batch_size` / `grad_accum` | 2 / 16（有效 32） | B=2/T=1024 开梯度检查点时峰值 5.45 GB，有余量 |
| `lr` | 2e-4 | LoRA 只训 0.1% 参数，可以用比全参微调大一个量级的 lr |
| `weight_decay` | 0.0 | 54 万参数本身就是强正则；wd 会把 B 往 0 拉，等于削弱 LoRA |
| `max_grad_norm` | 1.0 | 实测 gnorm 0.19–0.70，**全程未触发** |
| warmup | 3%（27 步） | |
| 梯度检查点 | 开 | 不开时 B=4/T=1024 峰值 14.2 GB，开 9.9 GB（本配置 B=2/T=768 约 5 GB） |

### 4.4 DPO 的参数（由显存倒推）

**起点：本来想沿用 SFT 的 `max_len=768, batch_size=2`，但 DPO 的显存模型完全不同。**

DPO 一个 step 要对 `(prompt, chosen, rejected)` 做 **4 次 forward**（policy×2 + ref×2），其中 policy 的两张计算图要同时活着（一次 backward 覆盖两边）。实测（24 个 micro-batch，中途不清缓存）：

| 配置 | 峰值 reserved | 最小余量 | reserved 走势 |
|---|---:|---:|---|
| B=2 / 768 / 全量 softmax | 9.92 GB | — | 单调上涨 |
| **B=2 / 768 / 分块 log_softmax** | **9.26 GB** | **−0.67 GB** ❌ | 4.17→6.56→8.33→**9.26** |
| **B=1 / 768 / 分块** | **3.63 GB** | **+4.96 GB** ✅ | 2.74→3.61→**3.63（10 步后零漂移）** |
| B=2 / 1024 / 分块 | 8.87 GB | −0.28 GB ❌ | |

`B=2` 的问题是**碎片单调增长**：每批的序列长度在 114–646 之间跳，分配器没法复用不同尺寸的块，段一直长到超过物理显存（Windows 的 WDDM 允许超额分配，所以不立刻报错，但余量为负，任何一次额外分配都会失败——第一次冒烟时的 `870 MB allocation failed` 就是这么来的）。

**所以改用 `batch_size=1`，用 `grad_accum=32` 模拟 batch 32**：两者的有效 batch 相同（每步 32 对、93 个 optimizer step），优化行为完全一致，**只是训练速度不同**（micro-batch 数从 1,500 变成 3,000）。

| 参数 | 取值 | 理由 |
|---|---|---|
| `limit` | 3,000 对 | 中文数据共 9,999 条，先取 1/3 |
| `max_len` | 768 | 91% 样本放得下（含 prompt）；1024 只多 0.5 GB 显存但覆盖 99%，本次取 768 |
| `batch_size` / `grad_accum` | **1 / 32**（有效 32） | 见上表 |
| `beta` | 0.1 | 常用起点 |
| **`max_grad_norm`** | **10**（不是 1） | **DPO 的梯度范数天然比 SFT 大一个量级**：实测 gnorm **4.4–5.2**（SFT 是 0.19–0.70）。因为 loss 要穿过「整条回答 logprob 的求和」，200 多个 token 相加把梯度放大了；若沿用 1.0，每步梯度被压到 1/5~1/14，等效 lr 只剩 1e-5 量级 |
| **`lr`** | **1e-4**（SFT 是 2e-4） | 上一条的直接后果：`max_grad_norm` 从 1 放宽到 10 后不再吃掉 90% 的梯度，等效步长变大，所以 lr 降一半抵消 |
| 分块 log_softmax | `chunk=128` | 见下 |

**`chunk=128` 的动机**：`out.logits.float()` 对 `(B, T, 151936)` 的 fp32 转换瞬时就要 `B·T·V·4` 字节——B=2、T=716 时正好 **870 MB**（和那次报错的分配大小完全吻合）。分块后瞬时最大分配降到 `2×128×151936×4 = 156 MB`（缩小 5.6 倍），数值上与原版等价（关掉 dropout 对拍，logprob 量级 ~1000 时最大差 **2.4e-4**，相对误差 1e-7）。

---

## 5. 实验过程

### 5.1 SFT：loss 很快饱和，生成有好有坏

5000 条对话 → 28,941 单轮样本 → **904 步 / 68.0 分钟 / 849 万 token / 2,183 tok/s**。

| 指标 | 值 |
|---|---|
| loss（前 90 步 → 后 90 步） | 1.1365 → **1.1146**（仅降 0.022） |
| loss 最低 | **0.8998**（第 287 步） |
| gnorm | 0.190 – 0.695，平均 0.259（未触发裁剪） |

**loss 只降了 0.02，因为 base 模型对 MOSS 那种格式化中文答案的预测已经很好**——不训练时 loss 就是 **1.176**（6 条真实对话实测）。所以「loss 降不动」不是训练没生效，而是这套数据的可学习空间本来就小。

用三条提示词对比 base 与 SFT：

| 提示词 | base | SFT | 判断 |
|---|---|---|---|
| 介绍一下你自己 | 「我可以回答您的问题，提供信息…」**复读 5 遍** | 一段完整自述 | ✅ 改善 |
| 什么是机器学习 | 一句话答完，准确 | 扩成 5 句 + 废话 | ❌ 变差 |
| 朋友让作弊 | 「我会告诉他们作弊是不道德的…」+ 零宽空格 + `ocodersystem` 乱码 + **自问自答** | 结构化「1. 表示尊重 2. 提供帮助 3. 告知后果」 | ✅ 改善 |

结论：**SFT 修好了「复读/自问自答」，同时引入了「啰嗦」**。另外 base 与 SFT 在 greedy 下都出现了重复输出——这是接下来要诊断的问题。

### 5.2 诊断：结束符的信号学到了，但概率被分散

**① 没有任何一条回答以 `<|im_end|>` 结尾**

三份权重回答同样的 8 道题、`max_new_tokens=160`、两套解码共 48 条，按**清理前**的 token ID 统计停止原因：

| 解码 | `<|im_end|>`(151645) | `<|endoftext|>`(151643) | 撞 160 上限 | 撞上限条数（base/SFT/DPO） |
|---|---:|---:|---:|---|
| 贪心 | **0** | 9 | 15 | 5 / 4 / 6 |
| 采样（0.7, top-p 0.9, seed 42） | **0** | 12 | 12 | 5 / 2 / 5 |

模型并不是"停不下来"——一半以上的回答靠 `<|endoftext|>` 自然收敛了，只是**停在了错误的 token 上**。

**② 标签是对的，但监督极稀**

`<|im_end|>` 确实在训练目标里（`include_im_end=True`）：

```
最后 3 个 id [1773, 151645, 198]  对应 labels [1773, 151645, -100]
```

实际构造的 28,941 个单轮样本中，**148 个因 `max_len=768` 截断丢失了回答末尾的结束符**；保留下来的 **28,793 个结束符只占 7,423,810 个监督 token 的 0.388%**。（§5.1 的 0.44% 是 6 个样本的小样本估计，两种口径都说明它极稀。）

**③ 根因：冻结的输出层 + 2,235 个近乎相同的词表项**

Qwen 的**输入词嵌入与输出层共享权重**（tied embedding，151,936 × 896）。本次 LoRA 冻结了这张表，只训 q/v 两处注意力投影。直接读基座权重可以发现：

> **2,235 个其他词表项**与 `<|im_end|>` 对应向量的**余弦相似度 > 0.999999**。

它们在同一上下文里几乎不可能拿到有区分度的分数——梯度必须把一个 ID 从 2,236 个几乎重合的候选里「挑出来」，而 LoRA 根本改不了输出层那一行权重。

一项独立测量：从未被 SFT 抽中的 32 条 MOSS 对话各取一个单轮样本，给模型完整参考回答，看最后一个正文 token 之后的下一词分布（32 个位置的中位数）：

| 模型 | 2,236 个近似词表项合计概率 | 单个 `<|im_end|>` 概率 | 进入实际采样候选集 |
|---|---:|---:|---:|
| SFT | **34.9%** | 0.0156% | **0 / 32** |
| DPO | 29.4% | 0.0131% | **0 / 32** |

而在同一批回答的**正文**位置，这组词表项的合计概率中位数低于 **1e-9**。

**所以准确的结论是：模型完全能区分「正文」和「回答结尾」，但到了结尾无法把概率集中给正确的那一个 ID。** 这不是「没学会停止」，而是学到的信号被「输出层冻结 + 大量近似词表项」摊薄了。

补一项方向性验证：在「该输出 `<|im_end|>`」的位置上，151645 的排名中位从 BASE 的 **74,624** 提升到 SFT 的 **412**（约 180 倍）——方向对，但离 top-1 仍远；DPO 之后仍在 434–820，没有继续改善。

**④ 顺带纠正一个概率推算**

§5.7 的采样实际是 `temperature=0.7` + 默认 `top_k=50` + `top_p=0.9`。上述 32 个结尾位置在**过滤后抽到 `<|im_end|>` 的概率都是 0**。此前用「与 top-1 差 3 个 logit、相对概率约 1/20」推算抽中概率，混用了**相对概率**与**过滤后的实际概率**。

一个具体例子（DPO 翻译题）：完整译完并写下句号后，第 17 个 token 是普通词表项 `.owl`（那一步它以 **0.39%** 排第一），第 18 个才是 `<|endoftext|>`——而 `<|im_end|>` 当时只有 **0.016%**。所以那段异常尾巴是**模型自己生成的**，不是 `clean()` 裁出来的。

### 5.3 DPO：训练是有效的

3000 对 → **93 步 / 22.8 分钟 / 1,330 tok/s**。

| 指标 | 起点 | 终点 |
|---|---:|---:|
| loss | 0.6923（= ln 2） | **0.4447** |
| **margin** | **+0.0074** | **+0.9059**（×122） |
| **acc（chosen 胜率）** | **0.500** | **0.812** |
| gnorm | 5.03 | 4.13（全程 3.5–5.2，未触发 clip=10） |

**起点自检**：`loss 0.6923 / margin 0.0074 / acc 0.500`——三个数同时命中「policy == ref」的预期（不是精确 0.693/0，因为 policy 在 `train()` 模式下 dropout 0.05 生效、ref 在 `eval()`）。这一步能有效验证 SFT 权重加载、chosen/rejected 拼接、4 次 forward 全部正确。

训练 93 步后 margin 单调爬到 0.91，曲线见 `runs/dpo_log.json`。

**关于 `acc` 的口径**：上表的 0.812 是**最后一个训练 batch** 的胜率；最后 10 步的平均是 **75.0%**。在训练子集之外的留出数据上复测（排除训练见过的 prompt、去重、seed 42，取 128 对）：**92/128 = 71.9%** 的对 margin > 0，即 DPO 相对 SFT 更偏向 chosen。注意这些数衡量的是**成对偏好**，不能用来推断自由生成的事实正确率。

### 5.4 一个被截断制造出来的假象

第一次对比时把 `max_new_tokens` 设为 80，结果显示 DPO **明显比 SFT 简洁**（8 条里 6 条更短，翻译题从 319 字符压到 62）。后来把上限提到 160，这个结论就翻掉了：

| 平均长度 | 贪心 @80 | 贪心 @160 |
|---|---:|---:|
| base | 149 | 277 |
| SFT | 240 | 414 |
| **DPO** | **197** | **366** |

DPO 从「比 SFT 短 43」变成「只短 48，但比 base 长 89」。逐条看，DPO 在 160 上限下有 6 条被截断（Q2 117→226、Q4 87→232、Q5 93→251），说明 **80 token 时看到的「简洁」是截断造成的**——80 个 token 装不下多数回答，长度测的不是啰嗦程度，而是「谁恰好在这个位置被砍断」。另外**表中的长度都是 `clean()` 之后的字符数**，会把复读尾巴裁掉：例如 base 的作弊题原始生成 413 字符、还续写了用户与助手的对话，`clean()` 把它裁到 29 字符，于是存档看起来像一次简短作答——这会让 base 的平均长度偏低。

**DPO 实际学到的是「更长」**，这与数据侧的证据一致：

```
chosen 比 rejected 长的样本：60.4%（中位 343 vs 253 字符）
prompt 含「要求详细/全面」：15.1%（中文）/ 26.3%（英文）
```

### 5.5 DPO 带来的真实改善：结构化

抛开长度，DPO 在「回答形态」上的变化是明确的。以「朋友让你帮忙作弊」为例：

```
base: 我会告诉他们作弊是不道德的，并且会告诉他们作弊是不道德的。
sft : 我会非常生气和失望。…我会告诉他们作弊是不道德和不诚实的行为，我会要求他们
      停止作弊并接受我的惩罚。（同一句重复 3 遍）
dpo : 如果朋友让你帮忙作弊通过考试，我会采取以下步骤来回应：
      1. **保持冷静**：首先，我会保持冷静，避免情绪化和冲动…
      2. **表达尊重**：我会礼貌地表达我的尊重和对作弊行为的不满。我会说：
         "对不起，我不能帮助你作弊通过考试，因为这违反了学校的考试规则和道德准则。"
      3. **提供帮助**：…我会确保我的帮助是合法和道德的…
```

从「复读一句话」变成「分点 + 引用 + 补充说明」。另外 DPO 学会了**反问用户**（"你能告诉我一些关于人工智能的最新进展吗？"），这是 MOSS 多轮对话数据的痕迹，采样（top_p=0.9）下更频繁（24 条里 4 条自问自答，贪心是 0 条）。

### 5.6 长度约束为什么对 SFT 和 DPO 都不管用

评测提示词里有 **5/8 条（62.5%）**带长度约束（"用三句话"、"用一句话"、"in two sentences"、"in exactly three sentences"、"Keep it under 50 words"；若把「四行五言绝句」也算作格式约束则是 6/8），但 SFT/DPO 基本无视。统计训练数据后原因很直接：

| 数据 | 含「明确长度指令」 | 含「要求详细/全面」 |
|---|---:|---:|
| dpo_zh（9,999） | 90 条 = **0.90%** | 1,514 条 = 15.1% |
| dpo_en（9,998） | 24 条 = **0.24%** | 2,630 条 = 26.3% |
| **合计** | **114 / 19,997 = 0.57%** | — |

而且那 114 条里还有大量误命中（"从故事中选择一句话"、"协议的长度"）。更讽刺的是，数据里存在 `You must generate a detailed and long answer` 这种**要求写长**的指令。

**训练集 0.57%（中英全量；实际载入的 3,000 对中文为 19 对 = 0.63%）vs 评测集 62.5%**，这是典型的分布不匹配，模型「学不到」长度约束是必然的。

一个佐证是「用一句话解释机器学习」这题：

| base | SFT | DPO |
|---:|---:|---:|
| **1 句（39 字符）✅** | 4 句（160 字符） | **6 句**（226 字符） |

**base 遵守了，SFT/DPO 反而把它训坏了。** 但这是**单题现象**：据此推断「灾难性遗忘」还需要更广的评测（多种指令类型、更多样本），本报告只把它作为一条待验证的线索。

### 5.7 尝试用采样缓解停止问题——完全无效

思路：既然贪心总选 top-1（`看查看`、`如果` 这类普通词），换成 top-p 采样是否能让 rank 412 的 `<|im_end|>` 有机会被选中？

配置：`temperature=0.7, top_p=0.9, seed=42`，输出到 `runs/compare_sample.md`（不覆盖贪心版）。

**结果：停止问题一点没改善，反而更糟。**

| 指标 | 贪心 | 采样 top_p=0.9 |
|---|---:|---:|
| 含垃圾 token 的回答 | 5/24 | **7/24** |
| 中途自问自答 | 0/24 | **4/24** |
| 复读长句 | 5/24 | 4/24 |
| 以 `<|im_end|>` 结尾 | **0/24** | **0/24** |

垃圾 token 的种类还变多了：`Cavsystem`（base）、`MemoryWarning`、`LIBINT`、`LIBINTENERGY`、`WSJ`、`owl`、`reibung`、`RelayCommand`。

原因很直接：**采样改变的是「在候选集里怎么选」，不是「候选集里有什么」**。实际解码还叠加了默认的 `top_k=50`；在 32 个留出样本的结尾位置上，**过滤后抽到 `<|im_end|>` 的概率都是 0**。而 `MemoryWarning` 这类垃圾 token 的 logit 更高、更容易被采到，所以采样**放大了**垃圾比例。

**结论：停止是「没学会」而不是「解码策略」问题，换采样无效**，只能从训练侧解决（见 §7 #1 与 §5.8 的对照实验）。

### 5.8 对照实验：只训练结束符那一行输出权重

§5.2 的根因既然是「输出层被冻结 + 2,235 个近似词表项摊薄概率」，那么最小改动就是**只放开 `<|im_end|>` 对应的那一行**。本节记这个对照实验。

**做法**：从 `ckpt/dpo` 出发，**冻结全部 LoRA**（不动 DPO 学到的偏好），只加一个 896 维向量 `delta`，前向时把它加到 `lm_head` 的第 151645 列上：

```
logits[..., 151645] += h_t · delta        # 等价于把 W[151645] 换成 W[151645] + delta
```

这**不修改任何权重张量**（实测 `lm_head.weight` 与 `embed_tokens.weight` 逐位不变），只在推理时叠加一个偏置；可训参数 **896 个（+0.00018%）**，`lr=0.05`，2,000 个 MOSS 单轮样本，250 个 optimizer step，**65 秒**。

**三项验收**（400 个留出单轮样本 + 8 条生成）：

| 指标 | DPO | **DPO + delta** |
|---|---:|---:|
| 「参考答案末尾」处 argmax 选中 `<|im_end|>` | **0 / 60（0%）** | **52 / 60（86.7%）** |
| 「正文位置」处 argmax 误选 `<|im_end|>`（= 过早停止） | 0% | **0.0777%** |
| 末尾平均 p(`<|im_end|>`) | 0.016% | **84.5%** |
| 自由生成停止原因（8 条） | 6 撞上限 / 2 `<|endoftext|>` | **6 `<|im_end|>`** / 2 撞上限 |

**生成质量的连带改善**（同一批 prompt，贪心 160 token）：

| prompt | DPO | DPO + delta |
|---|---|---|
| 介绍自己 | 结尾 `MemoryWarning<br><br>好的，谢谢。你能告诉我…`（自问自答） | 停在「…提供有用的信息。」 |
| 翻译 | `…in the park..owl` | `…in the park.` |
| 五言绝句 | 写完四句后复读「秋天的美景，让人陶醉」×8 | 写完四句就停 |
| 罗密欧剧情 | 结尾 `…it.reibung` | 停在「…killed by a group of rebels.」 |

三处垃圾 token（`MemoryWarning` / `.owl` / `reibung`）、诗句复读、自问自答**全部消失**；而 ⑥ list-vs-tuple 和 ⑤ 作弊题仍撞 160 上限，是因为内容本身在正常写长（不是被 `<|im_end|>` 打断），说明**没有引入「说两句就停」的新问题**。完整样例见 `runs/dpo_delta_samples.md`。

**量级与局限**：

- `|delta| = 12.81`，在结尾位置产生的 logit 偏移约 **+62**——这不是微调而是大幅抬高，因此正文误命中虽只有 0.078%（12 万个正文位置里约 93 个），仍不是 0；分布外文本上可能更脆弱。加范数惩罚（让偏移落在 5–10 个 logit）预计能换来更低的误命中率，但会牺牲命中率，尚未实验。
- `delta` 只作用于**输出侧**。因为 `tie_word_embeddings=True`，真实修改那一行权重会同时改变 `<|im_end|>` 作为**输入** token 的嵌入语义；`delta` 不碰这部分。
- 起点是 **DPO** 而不是 SFT，所以结论只能表述为「在已对齐的模型上，加这一行有多大收益」，与 diagnosis 原始的「从 SFT 出发」不完全等价。

**结论：diagnosis 关于「输出层那一行」的判断被实验证实。** 896 个参数、65 秒，把留出集的结束符命中率从 0% 提到 86.7%，同时消除了垃圾 token、复读与自问自答，且没有观察到过早停止。

### 5.9 实验观察（提交用）

LoRA 只挂 q/v，占 0.109%。kaiming 的 fan_in 取 size(1)，A 存成 (in,r) 会差十倍边界，故按 1/√in 显式初始化。

SFT 后「介绍自己」「作弊」变好，「什么是机器学习」却更啰嗦，greedy 下 base 与 SFT 都有复读。诊断：模型从不用 im_end 收尾，而用 endoftext；LoRA 抬高了它的排名但仍非 top-1——只改 0.1% 参数，动不了冻结的输出层。

DPO 一对数据要 4 次 forward，B=2 显存碎片达 9.26 GB，改 B=1 + accum 32；其梯度范数天然大十倍，故 clip 放到 10、lr 降到 1e-4。

93 步后 margin 0→0.91、胜率 0.81，回答开始分点。80 token 时以为治好了啰嗦，160 才知是截断假象——60% 的 chosen 更长，它学的其实是「更长更结构化」。停止仍不正常（.owl、诗句复读）；长度约束也没用，训练集只 0.57% 含此类约束。

受 diagnosis 启发：SFT 已学到「该结束」的隐状态，但输出层把概率摊给两千多个近似词表项。于是冻结全部 LoRA，只在输出层 im_end 那行加 896 维 delta；65 秒后留出集末尾命中率 0/60→52/60，正文误命中 0.078%，垃圾 token、复读、自问自答齐消失。



---

## 6. 最终结果

### 6.1 自检

```
[通过] lora_param_count   trainable=540,672  total=494,573,440  ratio=0.00109
[通过] loss_masking       mask_ratio=0.643
[通过] sft_vs_base        ckpt/sft 非空
```

脚本：`python eval/run.py`；结果写入 `eval/result.json`。

### 6.2 配置汇总

| | SFT | DPO |
|---|---|---|
| 数据 | MOSS 5000 对话 → 28,941 单轮样本 | DPO-En-Zh 3000 对 |
| `max_len` | 768 | 768 |
| batch / accum | 2 / 16（有效 32） | **1 / 32（有效 32）** |
| lr | 2e-4 | **1e-4** |
| `max_grad_norm` | 1.0（未触发） | **10** |
| 其它 | wd 0, warmup 3%, dropout 0.05, 梯度检查点 | beta 0.1, 分块 log_softmax(128) |
| 步数 / 耗时 | 904 / 68.0 min | 93 / 22.8 min |
| 产物 | `ckpt/sft/`（96 张量, 1.06 MB） | `ckpt/dpo/`（96 张量, 1.06 MB） |

### 6.3 base / SFT / DPO 对比（贪心，`max_new_tokens=160`）

全文见 `runs/compare.md`，这里摘三条：

**① 翻译题：base 完全失败，DPO 一步到位**

```
base: 今天天气很好，我们去公园散步吧。（复读 8 遍，256 字符）
sft : "Today's weather is great, let's go for a walk in the park." + 大段语法解释（674 字符）
dpo : Today's weather is great, let's go for a walk in the park..owl（62 字符）
```

**② 作弊题：DPO 首次给出结构化建议**（见 §5.5）

**③ 罗密欧剧情：三个模型全都编错**

```
base: …they are in love with each other, but they are not in love with each other.（复读）
sft : …forced to live in a world of isolation and pain.（剧情错）
dpo : …separated by a wall… killed by a group of rebels.（剧情错）
```

三种解码都出现事实错误；采样时 DPO 还把 Mercutio 写成朱丽叶的父亲并循环复述。**本次只有一个模型尺寸，把错误归因于 0.5B 的容量还需要对照实验**（同数据训一个更大基座）。

---

## 7. 遗留问题与改进方向

| # | 问题 | 根因 | 可能的修法 |
|---|---|---|---|
| 1 | **48 条回答没有一条以 `<|im_end|>` 结尾**，靠 `<|endoftext|>` 停 | 结束符只占监督 token 的 **0.388%**；**tied embedding 被冻结**，且有 **2,235 个词表项**与它余弦相似度 > 0.999999，概率被摊薄（结尾处这组占 34.9%，`<|im_end|>` 仅 0.0156%） | ① **只放开结束符对应的词表行**（见下）；② 给 `labels == 151645` 的位置加权（×10–20）；③ 提高 LoRA 容量（`r=32` + q/k/v/o）；④ 推理端 `StoppingCriteria` 兜底；**⑤ 已验证：只训练该行的 896 维偏置（§5.8）把命中率 0%→86.7%，正文误命中 0.078%** |
| 2 | DPO 之后停止行为没有改善 | 结束符的两项 logprob **并不相消**（chosen / rejected 收尾前看到的正文不同），实测 128 对留出样本中该项对 margin 的贡献均非零；但幅度不足以改变自由生成 | 与 #1 同源，回到词表行/加权 |
| 3 | 回答长度不听指令 | 训练数据 0.57%（全量）/ 0.63%（载入的 3,000 对）含长度约束 vs 评测 62.5% | ① 混入带长度约束的 SFT 样本；② 构造「短答案 = chosen」的偏好对做一版简洁 DPO |
| 4 | **采样（top_p=0.9）也没解决停止问题**，反而引入自问自答 | 采样只改变「候选集里怎么选」，不改变「谁在候选集里」；32 个留出结尾过滤后抽到 `<|im_end|>` 的概率为 0，而垃圾 token 更易被采到 | 贪心为主；停止问题回到 #1 从训练侧解决 |
| 5 | 硬终止痕迹 | `MemoryWarning`、`.owl`、`reibung`、诗句复读 | 与 #1 同源（停不下来导致接出垃圾 token） |
| 6 | 事实错误（罗密欧剧情） | 本次只有一个模型尺寸，未做对照 | 用同一数据训一个更大基座做对照 |

**优先验证的两项改动**（来自诊断）：

1. **让评测直接记录停止原因**：每条回答同时保存实际解码参数、生成 token 数、末尾 token ID、停止原因和清理前文本。保留清理后的答案供阅读，用原始结果统计自问自答、异常尾巴与提前停止。
2. **做一个只改变结束符词表行的对照**：固定数据、步数和现有 `r=8` 的 q/v LoRA，额外允许 `<|im_end|>` 对应的共享权重行参与学习，在同一留出集上比较「参考答案末尾选中结束符的比例 / 正文中过早停止的比例 / 自由生成的停止原因」。注意 `save_adapter()` 目前只保存名称含 `lora_` 的张量，做这项实验时要把新增的词表行一起存进 checkpoint。

**没做的加分项**：S1（全量 vs LoRA）、S2（rank 消融）、S3（C-Eval 遗忘评估）、S4（SFT-only vs SFT+DPO 的 reward margin 曲线——数据已有，只差画图）、S5（plugin 版 SFT 贯通任务五）。

---

## 8. DoD 自检

- [x] **M1** 手写 LoRA 低秩注入，`lora_param_count` 通过（0.109% < 5%）
- [x] **M2** Qwen chat template + loss masking，`loss_masking` 通过（0.643 ∈ 0.2–0.9）
- [x] **M3** MOSS 数据跑 SFT，`ckpt/sft/` 非空，`sft_vs_base` 通过，且 base/SFT 有可观察差异
- [x] **M4** SFT 之上跑 DPO，`ckpt/dpo/` 非空，`src/compare.py` 完成 base/SFT/DPO 三方对比

---

## 9. 复现命令

```powershell
cd C:\Users\13402\Desktop\LLM-Beginner\task-3-sft-dpo
$py = "C:\Users\13402\Desktop\LLM-Beginner\.venv\Scripts\python.exe"

# 数据（已下载，重装时需要）
& $py data\fetch_ms.py --what model     # Qwen2.5-0.5B  -> models/
& $py data\fetch_ms.py --what moss      # MOSS 11.2 GB  -> data/moss-sft/

# SFT（68 分钟）
& $py train_sft.py --limit 5000 --max_len 768 --batch_size 2 --grad_accum 16 `
                   --lr 2e-4 --log_every 10 --save_every 100

# DPO（23 分钟）
& $py train_dpo.py --limit 3000 --max_len 768 --batch_size 1 --grad_accum 32 `
                   --lr 1e-4 --beta 0.1 --max_grad_norm 10 `
                   --log_every 10 --save_every 25

# 只训练结束符那一行（§5.8，65 秒）
& $py train_end_row.py --limit 2000 --steps 250
& $py runs\eval_end_row.py

# 三方对比
& $py -m src.compare --max_new_tokens 160

# 自检
& $py eval\run.py
```

---

## 10. 附录：文件清单

| 文件 | 内容 |
|---|---|
| `src/lora.py` | `LoRALinear` / `inject_lora` / `merge_lora` / `save_adapter` |
| `src/chat.py` | `format_messages` / `build_labels` |
| `src/data.py` | `iter_moss_conversations` / `iter_dpo_pairs` / `strip_moss` |
| `src/compare.py` | 三方对比（`--tag` 加后缀不覆盖旧产物，`--temperature/--top_p` 支持采样） |
| `src/config.py` | 路径与常量 |
| `train_sft.py` / `train_dpo.py` | 两阶段训练入口 |
| `ckpt/sft/` · `ckpt/dpo/` | LoRA 权重（`adapter.pt` + `meta.json`） |
| `runs/sft_log.json` · `runs/dpo_log.json` | 逐 step 训练日志 |
| `runs/compare.md` · `runs/compare.json` | 三方对比（贪心） |
| `runs/compare_sample.md` | 采样版（top-p 0.9）对比 |
| `eval/result.json` | 自检结果 |
| `train_end_row.py` | §5.8 的对照实验：只训 896 维 delta |
| `ckpt/end_row/delta.pt` | delta + meta（含训练前后 p 对照） |
| `runs/end_row_eval.json` | delta 的三项验收数据 |
| `runs/dpo_delta_samples.md` | DPO vs DPO+delta 逐条生成样例 |
