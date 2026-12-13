from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

out_dir = Path(r"f:\guitar\backend\eval\outputs")
bef = json.loads((out_dir / "web_review_eval_before.json").read_text(encoding="utf-8"))
aft = json.loads((out_dir / "web_review_eval_after.json").read_text(encoding="utf-8"))

fams = ["clean", "ambient_fx", "crunch_rock", "lead_solo", "high_gain_metal"]
zh = ["清音/抒情", "氛围/合唱", "过载/日摇", "歌唱 Solo", "高增益/音墙"]


def to_mat(d: dict) -> np.ndarray:
    return np.array([[d["confusion_matrix"][t][p] for p in fams] for t in fams], dtype=int)


m_b, m_a = to_mat(bef), to_mat(aft)
vmax = max(int(m_b.max()), int(m_a.max()), 1)

fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), dpi=140)
fig.patch.set_facecolor("#1B1C22")

for ax, mat, info, label in [
    (axes[0], m_b, bef, "改版前 · 单一平铺 L2 距离 (v1)"),
    (axes[1], m_a, aft, "改版后 · 两阶段多分支路由 ToneRouter v2.1"),
]:
    ax.set_facecolor("#23252C")
    ax.imshow(mat, cmap="YlOrBr", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(zh, rotation=18, ha="right", color="#ECEAE4", fontsize=9.5)
    ax.set_yticklabels(zh, color="#ECEAE4", fontsize=9.5)
    ax.set_xlabel("模型预测音色族", color="#A2A8B8", fontsize=9.5)
    ax.set_ylabel("网络乐评基准音色族", color="#A2A8B8", fontsize=9.5)
    ax.set_title(
        f"{label}\nTop-1: {info['exact_top1_acc']*100:.1f}%  |  Macro-F1: {info['macro_f1']*100:.1f}%",
        color="#ECEAE4",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    for sp in ax.spines.values():
        sp.set_color("#343742")
    for i in range(5):
        for j in range(5):
            v = int(mat[i, j])
            c = "#ECEAE4" if v >= vmax * 0.65 else ("#1B1C22" if v > 0 else "#8E93A2")
            ax.text(j, i, str(v), ha="center", va="center", color=c, fontsize=13, fontweight="bold")

fig.suptitle(
    "网络乐评真实曲库（19 首）混淆矩阵优化前后对比",
    color="#D99A4E",
    fontsize=13.5,
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0.02, 1, 0.92])
dst = out_dir / "web_review_confusion_compare.png"
fig.savefig(str(dst), facecolor=fig.get_facecolor())
plt.close(fig)
print("Saved comparison heatmap:", dst)
