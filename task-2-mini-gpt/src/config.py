"""mini-GPT 的模型结构超参。

只放「决定模型长什么样」的参数——它们必须随 checkpoint 一起保存，
`load_for_eval` 才能原样重建网络。训练用的 batch/lr/steps 等放在 train.py，
tokenizer 的词表信息放在 ckpt/tokenizer.json，都不进这里。
"""
from dataclasses import dataclass, asdict


@dataclass
class MiniGPTConfig:
    # ---------- 词表 ----------
    # 必须等于 ckpt/tokenizer.json 里的 vocab_size（256 字节 + n_merges）
    vocab_size: int = 1024

    # ---------- 规模 ----------
    D_m: int = 128              # 隐藏维度
    H: int = 4                  # 注意力头数，必须整除 D_m
    n_layers: int = 4           # decoder block 层数
    D_ff: int | None = None     # FFN 中间维度，缺省 4 * D_m

    # ---------- 上下文 ----------
    block_size: int = 128       # 训练/推理的最大序列长度，也决定 RoPE cache 长度

    # ---------- 正则与位置编码 ----------
    dropout: float = 0.1        # 语料小，先用 0；过拟合再调 0.1
    pos_encoding: str = "rope"  # "rope" | "abs"（可学习绝对位置表，长度 block_size+1）
    rope_base: float = 10000.0  # RoPE 频率基底
    tie_weights: bool = True    # lm_head 与 token embedding 共享权重

    def __post_init__(self):
        if self.D_ff is None:
            self.D_ff = 4 * self.D_m
        if self.D_m % self.H != 0:
            raise ValueError(f"D_m={self.D_m} 必须能被 H={self.H} 整除")
        if self.block_size < 1:
            raise ValueError("block_size 必须为正")

    # ---------- 派生属性 ----------

    @property
    def head_dim(self) -> int:
        """每个头的维度 D = D_m / H。"""
        return self.D_m // self.H

    def num_params(self) -> int:
        """参数量估算：embedding + n_layers × (4·D_m² 注意力 + 2·D_m·D_ff)，不计 LayerNorm。

        tie_weights=True 时 lm_head 与 embedding 共享，不额外占参数。
        """
        emb = self.vocab_size * self.D_m * (1 if self.tie_weights else 2)
        per_layer = 4 * self.D_m**2 + 2 * self.D_m * self.D_ff
        pos = 0 if self.pos_encoding == "rope" else (self.block_size + 1) * self.D_m
        return emb + pos + self.n_layers * per_layer

    # ---------- 存取 ----------

    def to_dict(self) -> dict:
        """转成普通 dict，供 torch.save 写进 checkpoint（weights_only 只认基本类型）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MiniGPTConfig":
        return cls(**d)
