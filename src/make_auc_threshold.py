#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机器学习主线版图 2：三组特征在四种极短反应剔除条件下的 LOOCV AUC（真实数据，N = 59）。
数值取自仓库 results/tables/table7_sensitivity.csv（09 号脚本输出）。

用法（在 src/ 下）：python make_auc_threshold.py      # 输出中文版与英文版 PNG
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "results" / "figures"   # 与 make_figures.py 一致，产出不入库
AUC = {  # 150 ms, 250 ms, 300 ms, 个体化 5%
    "swald": [0.713, 0.666, 0.630, 0.667],
    "naive": [0.678, 0.669, 0.667, 0.668],
    "rfe":   [0.698, 0.646, 0.674, 0.644],
}
REMOVED = ["0.00%", "0.59%", "0.91%", "5.33%"]

TXT = {
    "zh": dict(font=["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"],
               xt=["150 ms\n（原研究）", "250 ms\n（主分析）", "300 ms", "个体化\n剔最快 5%"],
               rm="剔除比例", y="留一交叉验证 AUC",
               swald="SWald 模型参数", naive="朴素统计量", rfe="18 个描述统计量 + RFE",
               note="N = 59：单条 AUC 的 95% bootstrap 区间宽约 0.29，\n图中各点之间的差异均在抽样波动之内",
               title="剔除极快试次后，模型参数特征的 AUC 优势消失"),
    "en": dict(font=["DejaVu Sans"],
               xt=["150 ms\n(original)", "250 ms\n(main)", "300 ms", "Per-subject\nfastest 5%"],
               rm="removed", y="LOOCV AUC",
               swald="SWald model parameters", naive="Naive statistics", rfe="18 descriptive stats + RFE",
               note="N = 59: 95% bootstrap interval of a single AUC is ~0.29 wide;\nall differences shown are within sampling variability",
               title="Removing the fastest trials erases the model-feature advantage"),
}


def draw(lang):
    L = TXT[lang]
    plt.rcParams["font.sans-serif"] = L["font"] + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(4)
    styles = {"swald": ("#C44E52", "o", 2.4), "naive": ("#4C72B0", "s", 1.8), "rfe": ("#55A868", "^", 1.8)}
    for k, (c, m, lw) in styles.items():
        ax.plot(x, AUC[k], color=c, marker=m, lw=lw, ms=7, label=L[k])
    # 只标注关键的两列（150 ms 与 250 ms），其余数值见表 S1，避免标签重叠
    offsets = {("swald", 0): (8, 4), ("naive", 0): (8, -12), ("rfe", 0): (8, -4),
               ("swald", 1): (8, -13), ("naive", 1): (8, 5)}
    for (k, xi), off in offsets.items():
        v = AUC[k][xi]
        ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=off,
                    fontsize=8.5, color=styles[k][0], fontweight="bold" if k == "swald" else None)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{t}\n{L['rm']} {r}" for t, r in zip(L["xt"], REMOVED)], fontsize=8.8)
    ax.set_ylabel(L["y"])
    ax.set_ylim(0.60, 0.74)
    ax.set_xlim(-0.35, 3.55)
    ax.axvspan(-0.35, 0.5, color="#C44E52", alpha=0.06)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.8, frameon=False)
    ax.text(1.0, 0.606, L["note"], fontsize=8, color="0.35")
    ax.set_title(L["title"], fontsize=11, loc="left")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"fig_auc_threshold_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out.name)


if __name__ == "__main__":
    for lang in ("zh", "en"):
        draw(lang)
