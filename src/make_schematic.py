#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
机制示意图（投稿版图 1）：一个抢跑观测如何经由最大似然把整条分布拉向左侧，
以及差异污染如何把污染率写进特征。

(A) 真实 SWald 分布（v = 3.0, a = 1.2, T_er = 0.30 s）与一个 0.20 s 的抢跑观测：
    该观测落在分布不允许出现的区域（t < T_er）。
(B) 最大似然的应对：拟合分布取表 S2 中 1% 污染一行的平均估计
    （T_er = 0.057 s, a = 2.424, v = 3.745），整条分布被拉向左侧且变宽，
    平均反应时几乎不变（0.70 s）。
(C) 泄漏通道的流程。

用法（在 src/ 下）：python make_schematic.py            # 输出中文版与英文版 PNG
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent.parent / "results" / "figures"   # 与 make_figures.py 一致，产出不入库
TRUE = dict(v=3.0, a=1.2, ter=0.30)
FIT = dict(v=3.745, a=2.424, ter=0.057)   # 表 S2，1% 注入行
CONTAM = 0.20

TXT = {
    "zh": dict(
        font=["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"],
        A="(A) 一个抢跑观测落在分布之外", B="(B) 最大似然把整条分布拉向左侧", C="(C) 污染率如何变成特征",
        x="反应时（秒）", y="概率密度",
        true="真实分布", fit="含 1% 污染时的拟合分布",
        contam="抢跑观测\n0.20 s", ter_true="真实 $T_{er}$ = 0.30 s",
        ter_fit="拟合 $T_{er}$\n= 0.06 s", zero="密度为零\n无法容纳\n该观测",
        shift="$a$ +102%，$v$ +25%\n平均反应时不变",
        boxes=["两组污染率不同\n年轻 0.23% ／ 老年 0.97%", "参数被扭曲的幅度不同\n（方向相同）",
               "拟合参数携带了污染率", "分类器读到污染率\n真值为零的两维 AUC = 0.73"],
    ),
    "en": dict(
        font=["DejaVu Sans"],
        A="(A) A fast guess falls outside the distribution", B="(B) ML pulls the whole distribution left",
        C="(C) How the contamination rate becomes a feature",
        x="Response time (s)", y="Density",
        true="True", fit="Fitted (1% contamination)",
        contam="Fast\nguess\n0.20 s", ter_true="True $T_{er}$ = 0.30 s",
        ter_fit="Fitted $T_{er}$\n= 0.06 s", zero="Zero\ndensity:\ncannot\nfit it",
        shift="$a$ +102%, $v$ +25%\nmean RT unchanged",
        boxes=["Groups differ in contamination\nyoung 0.23% / older 0.97%", "Parameters distorted by\ndifferent amounts (same direction)",
               "Fitted parameters carry\nthe contamination rate", "Classifier reads the rate\nAUC = 0.73 on zero-effect features"],
    ),
}


def swald_pdf(t, v, a, ter):
    s = np.clip(t - ter, 1e-9, None)
    f = a / np.sqrt(2 * np.pi * s ** 3) * np.exp(-(a - v * s) ** 2 / (2 * s))
    return np.where(t > ter, f, 0.0)


def draw(lang):
    L = TXT[lang]
    plt.rcParams["font.sans-serif"] = L["font"] + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    t = np.linspace(0.0, 1.3, 2000)
    f_true, f_fit = swald_pdf(t, **TRUE), swald_pdf(t, **FIT)
    ymax = max(f_true.max(), f_fit.max()) * 1.18

    fig = plt.figure(figsize=(12.5, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.92], wspace=0.28)
    C_TRUE, C_FIT, C_BAD = "#4C72B0", "#DD8452", "#C44E52"

    # (A)
    ax = fig.add_subplot(gs[0])
    ax.fill_between(t, f_true, color=C_TRUE, alpha=0.18)
    ax.plot(t, f_true, color=C_TRUE, lw=2, label=L["true"])
    ax.axvspan(0, TRUE["ter"], color="0.92", zorder=0)
    ax.axvline(TRUE["ter"], color=C_TRUE, ls="--", lw=1.2)
    ax.text(TRUE["ter"] + 0.02, ymax * 0.90, L["ter_true"], color=C_TRUE, fontsize=9.5)
    ax.plot([CONTAM], [0], marker="v", ms=11, color=C_BAD, clip_on=False, zorder=5)
    ax.annotate(L["contam"], xy=(CONTAM, 0.05 * ymax), xytext=(0.03, 0.36 * ymax),
                color=C_BAD, fontsize=9.5, arrowprops=dict(arrowstyle="->", color=C_BAD))
    ax.text(0.012, 0.80 * ymax, L["zero"], fontsize=8.6, color="0.35", va="top")
    ax.set_title(L["A"], fontsize=11, loc="left")

    # (B)
    bx = fig.add_subplot(gs[1], sharey=ax)
    bx.plot(t, f_true, color=C_TRUE, lw=1.6, alpha=0.55, label=L["true"])
    bx.fill_between(t, f_fit, color=C_FIT, alpha=0.18)
    bx.plot(t, f_fit, color=C_FIT, lw=2, label=L["fit"])
    bx.axvline(FIT["ter"], color=C_FIT, ls="--", lw=1.2)
    bx.axvline(TRUE["ter"], color=C_TRUE, ls=":", lw=1.0, alpha=0.7)
    bx.text(FIT["ter"] + 0.02, ymax * 0.97, L["ter_fit"], color=C_FIT, fontsize=9.5, va="top",
            bbox=dict(fc="white", ec="none", pad=1.0), zorder=6)
    bx.plot([CONTAM], [0], marker="v", ms=11, color=C_BAD, clip_on=False, zorder=5)
    bx.add_patch(FancyArrowPatch((TRUE["ter"], 0.62 * ymax), (FIT["ter"] + 0.01, 0.62 * ymax),
                                 arrowstyle="-|>", mutation_scale=14, color="0.25", lw=1.4))
    bx.text(0.80, 0.42 * ymax, L["shift"], fontsize=9.3, color="0.2",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0), zorder=6)
    bx.legend(loc="upper right", fontsize=8.4, frameon=False, handlelength=1.6)
    bx.set_title(L["B"], fontsize=11, loc="left")

    for a_ in (ax, bx):
        a_.set_xlim(0, 1.3); a_.set_ylim(0, ymax)
        a_.set_xlabel(L["x"]); a_.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(L["y"])
    plt.setp(bx.get_yticklabels(), visible=False)

    # (C)
    cx = fig.add_subplot(gs[2]); cx.axis("off"); cx.set_xlim(0, 1); cx.set_ylim(0, 1)
    cx.set_title(L["C"], fontsize=11, loc="left")
    ys = [0.86, 0.61, 0.36, 0.11]
    for i, (y, s) in enumerate(zip(ys, L["boxes"])):
        col = C_BAD if i == len(ys) - 1 else "0.35"
        cx.add_patch(FancyBboxPatch((0.06, y - 0.085), 0.88, 0.17, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    fc="white", ec=col, lw=1.4))
        cx.text(0.5, y, s, ha="center", va="center", fontsize=9.2, color=col if i == len(ys) - 1 else "0.15")
        if i < len(ys) - 1:
            cx.add_patch(FancyArrowPatch((0.5, y - 0.09), (0.5, ys[i + 1] + 0.09),
                                         arrowstyle="-|>", mutation_scale=13, color="0.35", lw=1.3))

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"fig_schematic_{lang}.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    for lang in ("zh", "en"):
        draw(lang)
