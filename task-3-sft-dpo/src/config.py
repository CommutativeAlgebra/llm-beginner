from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR   = ROOT / "models" / "Qwen2.5-0.5B"     # 自检写死这个路径
DATA_DIR    = ROOT / "data"
MOSS_DIR    = DATA_DIR / "moss-sft"
DPO_DIR     = DATA_DIR / "dpo"
CKPT_DIR    = ROOT / "ckpt"
SFT_DIR     = CKPT_DIR / "sft"                     # M3 产物
DPO_CKPT_DIR= CKPT_DIR / "dpo"                     # M4 产物
RUNS_DIR    = ROOT / "runs"                        # 日志/曲线
FIG_DIR     = ROOT / "figures"

MOSS_JSONL  = MOSS_DIR / "moss-003-sft-no-tools.jsonl"
DPO_JSON    = DPO_DIR / "dpo_zh.json"
MOSS_TOTAL_LINES = 1_074_551                        # 抽样用

# Qwen2.5 特殊 token
IM_START = 151644
IM_END   = 151645
EOT      = 151643
IGNORE_INDEX = -100

# role 名对应的单 token id（纯 id 走查时用）
ROLE_USER      = 872
ROLE_ASSISTANT = 77091
ROLE_SYSTEM    = 8948

DEFAULT_SYSTEM = "You are a helpful assistant."

# LoRA
DEFAULT_TARGETS = ("q_proj", "v_proj")
DEFAULT_R = 8
DEFAULT_ALPHA = 16
DEFAULT_LORA_DROPOUT = 0.05

# 训练
DEFAULT_MAX_LEN = 1024
DEFAULT_BATCH = 8
DEFAULT_GRAD_ACCUM = 4
DEFAULT_LR_SFT = 2e-4
DEFAULT_LR_DPO = 5e-5
DEFAULT_BETA  = 0.1