#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
19 路线比较的置信区间与双侧 DeLong 检验（机器学习主线版表 1）

读取 04 与 06 号脚本保存的逐例 out-of-fold 预测（250 ms 主分析口径），
计算四条路线的 AUC、被试层面 bootstrap 95% 置信区间（2,000 次），
以及 SWald 路线与其余三条路线的双侧 DeLong 检验。
DTW 路线（08 号）没有保存逐例预测，不在此列。

用法（在 src/ 下）：python 19_route_comparison.py
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score

from delong import delong_roc_test

PRED_ALL = Path("../results/predictions_all.csv")
PRED_CNN = Path("../results/predictions_cnn.csv")
N_BOOT, SEED = 2000, 42


def boot_ci(y, p, rng, n=N_BOOT):
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    P, C = pd.read_csv(PRED_ALL), pd.read_csv(PRED_CNN)
    assert (P.true_label.values == C.true_label.values).all(), "两份预测的被试顺序不一致"
    y = P.true_label.values.astype(int)
    routes = {"一、SWald 模型参数（LR）": P.TG_lr.values, "二、朴素统计量（LR）": P.RT_lr.values,
              "三、描述统计量 + RFE（LR）": P.DD_lr.values, "四、1D-CNN": C.CNN.values}
    rng = np.random.default_rng(SEED)
    print(f"N = {len(y)}（老年 {y.sum()}）\n")
    for name, p in routes.items():
        lo, hi = boot_ci(y, p, rng)
        print(f"  {name:22} AUC = {roc_auc_score(y, p):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print("\n双侧 DeLong 检验（与路线一比较）：")
    base = routes["一、SWald 模型参数（LR）"]
    for name in list(routes)[1:]:
        a1, a2, z, pv = delong_roc_test(y, base, routes[name], alternative="two-sided")
        print(f"  路线一 vs {name:20} ΔAUC = {a1 - a2:+.3f}  z = {z:+.2f}  p = {pv:.3f}")
    print("\n稳健性对照（SVM / 随机森林）：")
    for clf in ("svm", "rf"):
        print(f"  {clf}: " + "，".join(f"{g} {roc_auc_score(y, P[f'{g}_{clf}']):.3f}" for g in ("TG", "RT", "DD")))


if __name__ == "__main__":
    main()
