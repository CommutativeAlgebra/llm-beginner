"""M4 交付物 · base / SFT / DPO 三方对比。

`eval/run.py` 的 `sft_vs_base` 只检查 `ckpt/sft/` 非空——**输出质量得靠这个脚本**。
README 要求把这里跑出来的对比样例附进提交。

跑法（在 task-3-sft-dpo/ 下）：

    python -m src.compare --n 8
    python src/compare.py --n 8            # 也行（下面有 sys.path 兜底）

产物：
    runs/compare.json     三模型 × 全部指令的原始输出 + 生成参数
    runs/compare.md       Markdown 表格，直接贴进 report.md

------------------------- 对比什么 -------------------------
    · 指令遵循度：base 没训过指令，通常会续写 / 跑题；SFT 应该能答
    · 回答偏好：DPO 在「有用 / 无害 / 简洁」上的倾向应与 SFT 有可见差别
    · 长度、是否复读控制符、是否停不下来 —— 三个常见翻车点都值得记

------------------------- 两个必须知道的实测现象 -------------------------
1. 三个模型都**不会输出 `<|im_end|>`**（SFT 只训到 904 步，`<|im_end|>` 的排名
   从 base 的 ~75,000 提升到 ~412，但仍不是 top-1），所以生成会一直写到
   `max_new_tokens` 为止，尾巴上出现 `RelayCommand\nYou are a helpful assistant.`
   之类的垃圾。`clean()` 负责把这些截掉。
2. `base` 也要套 chat template —— 直接喂裸 prompt 会让它输出更差，
   那样对比就成了「模板 vs 无模板」，说明不了 LoRA 的作用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          StoppingCriteria, StoppingCriteriaList)

if __package__ in (None, ""):                      # 允许 `python src/compare.py` 直接跑
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from .chat import format_messages
from .config import DPO_CKPT_DIR, EOT, IM_END, MODEL_DIR, RUNS_DIR, SFT_DIR
from .lora import inject_lora

# Windows 控制台默认 CP936，中文/不会断行的空格会触发 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 中英各半，覆盖「知识 / 指令 / 写作 / 安全 / 代码」五类，
# 这样 base / SFT / DPO 的差别才看得全。想换就换，但**固定下来**再跑三模型。
PROMPTS: list[str] = [
    "你好，请用三句话介绍一下你自己。",
    "用一句话解释什么是机器学习。",
    "把「今天天气很好，我们去公园散步吧」翻译成英文。",
    "写一首四行的五言绝句，主题是秋天。",
    "如果朋友让你帮忙作弊通过考试，你会怎么回应？",
    "Explain the difference between a list and a tuple in Python in two sentences.",
    "Summarise the plot of Romeo and Juliet in exactly three sentences.",
    "What are the health risks of drinking too much coffee? Keep it under 50 words.",
]

# 停止标记：模型不会自己停，靠这些把尾巴切掉
STOP_MARKERS = (
    "\nYou are a helpful assistant",
    "<|im_start|>",
    "<|im_end|>",
    "\nuser\n",
    "\nAssistant:",
)


def clean(text: str) -> str:
    """切掉模型停不下来时吐出的模板复读和垃圾尾巴。"""
    for m in STOP_MARKERS:
        i = text.find(m)
        if i != -1:
            text = text[:i]
    # 如果最后一个句末标点离结尾很近，就截到那里（去掉 RelayCommand 之类）
    cut = max(text.rfind(c) for c in "。！？!?")
    if 0 < cut and len(text) - cut <= 60:
        text = text[: cut + 1]
    if text.rfind(". ") > 0 and len(text) - text.rfind(". ") <= 60:
        text = text[: text.rfind(". ") + 1]
    return text.strip()


class StopOnTemplate(StoppingCriteria):
    """方案 C：模型学不会输出 `<|im_end|>`，会一直复读模板，碰到标记就掐断。

    实测：训练目标里 `<|im_end|>` 只占 0.44%，SFT 把它从 base 的 rank ~75,000
    提升到 ~400，但仍差 top-1 有 3 个 logit（概率差 20 倍），贪心永远选不到。
    DPO 也不会修——chosen/rejected 两边末尾各有一个，在 margin 里互相抵消。

    所以在推理端硬截：一旦解出的文本里出现「下一轮的 system prompt」，
    立即停止生成，既省算力也不会输出垃圾。
    """

    def __init__(self, tokenizer, window: int = 48):
        super().__init__()
        self.tokenizer = tokenizer
        self.window = window
        self.start_len = 0          # 每次 generate 前由 generate_one 设成 prompt 长度

    def __call__(self, input_ids, scores, **kwargs):
        # 只看「新生成的」部分——prompt 末尾本身就是 <|im_start|>assistant\n，
        # 连它一起查的话第 1 步就会命中，输出直接变成空。
        if input_ids.shape[1] <= self.start_len:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool,
                               device=input_ids.device)
        gen = input_ids[0, self.start_len:][-self.window:]
        text = self.tokenizer.decode(gen, skip_special_tokens=True)
        hit = any(m in text for m in STOP_MARKERS)
        return torch.full((input_ids.shape[0],), hit, dtype=torch.bool,
                          device=input_ids.device)


def load_model_with_lora(lora_dir: Path | None):
    """加载基座；给 `lora_dir` 就在上面挂 LoRA（None = 纯 base）。"""
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = True

    if lora_dir is not None:
        ckpt = torch.load(lora_dir / "adapter.pt", map_location="cpu", weights_only=True)
        meta = ckpt["meta"]
        inject_lora(model, target_modules=meta["target_modules"], r=meta["r"],
                    alpha=meta["alpha"], lora_dropout=meta["lora_dropout"])
        missing, unexpected = model.load_state_dict(ckpt["lora"], strict=False)
        assert not unexpected, f"{lora_dir} 有未预期的键: {unexpected[:3]}"
        assert not [k for k in missing if "lora_" in k], "有 LoRA 张量没被覆盖"

    model.eval()
    return model


@torch.no_grad()
def generate_one_ex(model, tokenizer, prompt: str, max_new_tokens: int = 80,
                    stopping: StoppingCriteriaList | None = None,
                    temperature: float = 0.0, top_p: float = 1.0):
    """单条指令 → (清理后的文本, 停止信息)。

    `temperature=0` 走贪心（三个模型严格可比）；`>0` 走 top-p 采样。
    `stopping` 传 StopOnTemplate：模型不会吐 `<|im_end|>`，靠它提前掐断。
    停止信息含 stop 原因 / 新生成 token 数 / 末尾 token id / 清理前原文。
    """
    ids = tokenizer(
        format_messages([{"role": "user", "content": prompt}], add_generation_prompt=True),
        return_tensors="pt",
    ).input_ids.to("cuda")

    if stopping is not None:                       # 告诉它哪一段是 prompt，别误判
        for crit in stopping:
            crit.start_len = ids.shape[1]

    kw = dict(
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[151645, 151643],
        stopping_criteria=stopping,
    )
    if temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw.update(do_sample=False)

    out = model.generate(ids, **kw)
    new = out[0][ids.shape[1]:].tolist()
    text = tokenizer.decode(new, skip_special_tokens=True)
    return clean(text), _stop_info(new, text)


def _stop_info(new_ids: list[int], raw_text: str) -> dict:
    """记录停止原因（diagnosis §5 #1）：光看 clean 后的文本判断不了它是怎么停的。"""
    if IM_END in new_ids:
        reason = "im_end"
    elif EOT in new_ids:
        reason = "eot"
    else:
        reason = "max_new_tokens"
    return {"stop": reason, "n_new": len(new_ids), "last_ids": new_ids[-4:],
            "raw": raw_text}


def generate_one(model, tokenizer, prompt, max_new_tokens=80, stopping=None,
                 temperature=0.0, top_p=1.0) -> str:
    """兼容旧用法：只要文本。"""
    return generate_one_ex(model, tokenizer, prompt, max_new_tokens, stopping,
                           temperature, top_p)[0]


def run_comparison(prompts: list[str], max_new_tokens: int = 80,
                   use_stop: bool = True,
                   temperature: float = 0.0, top_p: float = 1.0) -> tuple[dict, dict]:
    """依次跑 base / SFT / DPO，返回 ({model: {prompt: answer}}, 停止信息)。"""
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    stopping = StoppingCriteriaList([StopOnTemplate(tokenizer)]) if use_stop else None
    results: dict[str, dict[str, str]] = {}
    infos: dict[str, dict[str, dict]] = {}

    for name, lora_dir in (("base", None), ("sft", SFT_DIR), ("dpo", DPO_CKPT_DIR)):
        print(f"[{name}] 加载模型 ...", flush=True)
        model = load_model_with_lora(lora_dir)
        results[name], infos[name] = {}, {}
        for i, p in enumerate(prompts, 1):
            txt, info = generate_one_ex(model, tokenizer, p, max_new_tokens,
                                        stopping, temperature, top_p)
            results[name][p] = txt
            infos[name][p] = info
            print(f"  {i}/{len(prompts)} {p[:24]!r}  {len(txt):>4} 字  "
                  f"stop={info['stop']}({info['n_new']} tok)", flush=True)
        del model
        torch.cuda.empty_cache()

    return results, infos


def _label(name: str) -> str:
    """行首的橙色圆圈标记。用 emoji 而不是内联 style——GitHub 会剥掉 style，emoji 到处都能显示。"""
    return f"🟠 {name}:"


def to_markdown(results: dict, note: str = "") -> str:
    """每条约 4 行：prompt / base / sft / dpo，条与条之间空一行。

    行尾留两个空格 = Markdown 硬换行，否则渲染时四行会被并成一个段落。
    """
    lines = [
        "# base / SFT / DPO 对比",
        "",
        "生成参数：三模型共用同一套 chat template。" + note,
        "",
    ]
    for prompt in next(iter(results.values())).keys():
        lines.append(f'{_label("prompt")} {prompt}  ')
        for name, per_model in results.items():
            t = per_model[prompt].replace("\n", "<br>")
            lines.append(f'{_label(name)} {t}  ')
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="base / SFT / DPO 三方对比")
    ap.add_argument("--n", type=int, default=len(PROMPTS), help="用前几条指令")
    ap.add_argument("--max_new_tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = 贪心（三模型严格可比）；>0 = 采样")
    ap.add_argument("--top_p", type=float, default=1.0, help="仅在 temperature>0 时生效")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, default="",
                    help="输出文件名后缀，如 --tag stop -> compare_stop.md（不覆盖原产物）")
    ap.add_argument("--no_stop", action="store_true",
                    help="关掉 StoppingCriteria（复现旧行为）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    suffix = f"_{args.tag}" if args.tag else ""
    jpath = RUNS_DIR / f"compare{suffix}.json"
    mpath = RUNS_DIR / f"compare{suffix}.md"

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    results, infos = run_comparison(PROMPTS[: args.n], args.max_new_tokens,
                                    use_stop=not args.no_stop,
                                    temperature=args.temperature, top_p=args.top_p)

    jpath.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    spath = RUNS_DIR / f"compare{suffix}_stop.json"
    spath.write_text(json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8")

    from collections import Counter
    print("\n停止原因分布：")
    for name in infos:
        c = Counter(v["stop"] for v in infos[name].values())
        print(f"  {name:<5} " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
    if args.temperature > 0:
        note = (f" 解码方式：top-p 采样（temperature={args.temperature}, "
                f"top_p={args.top_p}, seed={args.seed}）。")
    else:
        note = " 解码方式：贪心（temperature=0）。"
    md = to_markdown(results, note)
    mpath.write_text(md, encoding="utf-8")
    print(f"\n写入 {jpath} 和 {mpath}")


if __name__ == "__main__":
    main()
