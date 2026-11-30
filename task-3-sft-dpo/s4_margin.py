"""S4：SFT-only vs SFT+DPO 的 reward margin 曲线 + 留出集验证。

三块内容：
  a) 训练期的 margin / acc 曲线（来自 runs/dpo_log.json）
  b) 留出集（训练之外、去重、seed 42，128 对）上的 margin 分布
  c) 留出集上 chosen / rejected 的平均 log 概率：SFT vs DPO
"""
import sys, io, json, random
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, ".")

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

import train_dpo as T
from src.config import DPO_CKPT_DIR, DPO_JSON, MODEL_DIR, RUNS_DIR, SFT_DIR
from src.data import iter_dpo_pairs

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BETA, N_HOLD, SEED, MAXLEN, TRAIN_N = 0.1, 128, 42, 768, 3000
FIG = RUNS_DIR.parent / "figures"
FIG.mkdir(exist_ok=True)

tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

# ---------- 留出集：跳过训练用掉的前 3000 对，去重 prompt，seed 42 抽 128 对 ----------
pairs = list(iter_dpo_pairs(DPO_JSON, tok, MAXLEN, TRAIN_N + 6000))
train_prompts = {tuple(p) for p, c, r in pairs[:TRAIN_N]}
rest = [(p, c, r) for p, c, r in pairs[TRAIN_N:]]
seen, uniq = set(), []
for p, c, r in rest:
    if tuple(p) in train_prompts or tuple(p) in seen:
        continue
    seen.add(tuple(p))
    uniq.append((p, c, r))
random.Random(SEED).shuffle(uniq)
hold = uniq[:N_HOLD]
print(f"留出候选 {len(rest)} 对 -> 去重后 {len(uniq)} 对 -> 抽 {len(hold)} 对")


def load(ckpt_dir):
    m = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16,
                                             device_map="cuda")
    m.config.use_cache = False
    ck = torch.load(ckpt_dir / "adapter.pt", map_location="cpu", weights_only=True)
    mt = ck["meta"]
    T.inject_lora(m, mt["target_modules"], mt["r"], mt["alpha"], mt["lora_dropout"])
    m.load_state_dict(ck["lora"], strict=False)
    m.eval()
    return m


@torch.no_grad()
def seq_lp(model, ids):
    ids = torch.tensor([ids], device="cuda")
    att = torch.ones_like(ids)
    lab = ids.clone()
    return float(T.sequence_logprob(model, ids, att, lab))


sft = load(SFT_DIR)
dpo = load(DPO_CKPT_DIR)

rows = []
for i, (p, c, r) in enumerate(hold, 1):
    lp = {"sft_c": seq_lp(sft, p + c), "sft_r": seq_lp(sft, p + r),
          "dpo_c": seq_lp(dpo, p + c), "dpo_r": seq_lp(dpo, p + r)}
    m = BETA * ((lp["dpo_c"] - lp["sft_c"]) - (lp["dpo_r"] - lp["sft_r"]))
    lp["margin"] = m
    rows.append(lp)
    if i % 32 == 0:
        print(f"  {i}/{len(hold)}")

margins = np.array([x["margin"] for x in rows])
pos_rate = float((margins > 0).mean())
sft_acc = float(np.mean([x["sft_c"] > x["sft_r"] for x in rows]))
dpo_acc = float(np.mean([x["dpo_c"] > x["dpo_r"] for x in rows]))
print(f"绝对打分成对准确率: SFT {sft_acc:.1%} / DPO {dpo_acc:.1%}"
      f"（margin>0 {pos_rate:.1%}）")
print(f"\n留出集 margin: 均值 {margins.mean():+.4f}  中位 {np.median(margins):+.4f}  "
      f">0 的比例 {pos_rate:.1%}")

# ---------- 画图 ----------
log = json.load(open(RUNS_DIR / "dpo_log.json", encoding="utf-8"))
steps = [d["step"] for d in log]
margin_t = np.array([d["margin"] for d in log])
acc_t = np.array([d["acc"] for d in log])
loss_t = np.array([d["loss"] for d in log])


def smooth(x, k=5):
    if len(x) < k:
        return x
    pad = np.r_[x[:k - 1], x]
    return np.convolve(pad, np.ones(k) / k, mode="valid")


fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
axes = axes.ravel()

ax = axes[0]
ax.plot(steps, margin_t, color="#bbb", lw=0.9, label="margin（逐 step）")
ax.plot(steps, smooth(margin_t), color="#d9480f", lw=2, label="margin（5 步滑动平均）")
ax.set_xlabel("optimizer step")
ax.set_ylabel("reward margin  β·(Δlogπ_c − Δlogπ_r)")
ax.set_title("(a) DPO 训练期 margin：0.007 → 0.906", fontsize=11)
ax.axhline(0, color="#666", lw=0.8, ls=":")
ax2 = ax.twinx()
ax2.plot(steps, acc_t, color="#1971c2", lw=1.2, ls="--", label="acc（chosen 胜率）")
ax2.set_ylabel("chosen 胜率", color="#1971c2")
ax2.tick_params(axis="y", colors="#1971c2")
ax2.set_ylim(0, 1.05)
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
ax.grid(alpha=0.25)

ax = axes[1]
ax.plot(steps, loss_t, color="#bbb", lw=0.9)
ax.plot(steps, smooth(loss_t), color="#2b8a3e", lw=2)
ax.axhline(0.6931, color="#666", lw=0.8, ls=":")
ax.text(2, 0.700, "ln 2 = 0.6931（policy == ref）", fontsize=8, color="#666")
ax.set_xlabel("optimizer step")
ax.set_ylabel("DPO loss")
ax.set_title("(b) loss：0.6923 → 0.4447", fontsize=11)
ax.grid(alpha=0.25)

ax = axes[2]
ax.hist(margins, bins=26, color="#5f3dc4", alpha=0.78, edgecolor="white")
ax.axvline(0, color="#c92a2a", lw=1.6)
ax.axvline(margins.mean(), color="#e8590c", lw=1.6, ls="--")
ax.set_xlabel("margin（DPO policy vs SFT ref）")
ax.set_ylabel("对数")
ax.set_title(f"(c) 留出集 {len(margins)} 对：{pos_rate:.1%} 的 margin > 0", fontsize=11)
ax.text(0.03, 0.95, f"均值 {margins.mean():+.3f}\n中位 {np.median(margins):+.3f}",
        transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
ax.grid(alpha=0.25)

ax = axes[3]
names = ["SFT-only\n（绝对打分）", "DPO\n（绝对打分）", "DPO\n（相对 SFT 的 margin）"]
vals = [sft_acc, dpo_acc, pos_rate]
cols = ["#868e96", "#5f3dc4", "#e8590c"]
bars = ax.bar(names, [v * 100 for v in vals], color=cols, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1.2, f"{v:.1%}",
            ha="center", fontsize=10, fontweight="bold")
ax.axhline(50, color="#c92a2a", lw=1.2, ls=":")
ax.text(2.45, 51.5, "随机基线 50%", fontsize=8, color="#c92a2a", ha="right")
ax.set_ylim(0, 100)
ax.set_ylabel("chosen 胜出比例（%）")
ax.set_title("(d) 绝对打分 vs 相对 margin：DPO 未提升绝对准确率", fontsize=11)
ax.tick_params(axis="x", labelsize=8)
ax.grid(alpha=0.25, axis="y")

fig.suptitle("S4 · SFT-only vs SFT+DPO：reward margin 曲线与留出集验证", fontsize=13)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"s4_margin.{ext}", dpi=160, bbox_inches="tight")
print(f"\n图已保存 {FIG / 's4_margin.png'}")

# ---------- 附：chosen / rejected 平均 log 概率 ----------
import statistics as st
out = {
    "n_hold": len(hold), "pos_rate": pos_rate,
    "margin_mean": float(margins.mean()), "margin_median": float(np.median(margins)),
    "sft_logp_chosen": st.mean(x["sft_c"] for x in rows),
    "sft_logp_rejected": st.mean(x["sft_r"] for x in rows),
    "dpo_logp_chosen": st.mean(x["dpo_c"] for x in rows),
    "dpo_logp_rejected": st.mean(x["dpo_r"] for x in rows),
    "margins": [round(x["margin"], 4) for x in rows],
    "sft_pairwise_acc": sft_acc,
    "dpo_pairwise_acc": dpo_acc,
    "per_pair": [{k: round(v, 3) for k, v in x.items()} for x in rows],
}
(RUNS_DIR / "s4_holdout.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\n=== 留出集平均序列 log 概率 ===")
print(f"  SFT  chosen {out['sft_logp_chosen']:>9.1f}   rejected {out['sft_logp_rejected']:>9.1f}")
print(f"  DPO  chosen {out['dpo_logp_chosen']:>9.1f}   rejected {out['dpo_logp_rejected']:>9.1f}")
print(f"  写入 {RUNS_DIR / 's4_holdout.json'}")
