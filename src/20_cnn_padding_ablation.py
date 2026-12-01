#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20 消融实验：1D-CNN 的补零是否把序列长度泄漏给了分类器

背景
----
06 号脚本让 1D-CNN 读取每名被试的前 150 个试次，不足 150 个的补零（250 ms 口径下 59 人中
有 12 人需要补零，其中老年组 9 人）。而两组试次数的离散程度相差约四倍（见 08 号）。
若 CNN 读到的是"哪里开始补零"，它的 AUC 就部分来自序列长度，而不是反应时模式。

做法
----
完全复用 06 号的网络结构、训练设置、逐位置标准化与留一交叉验证，只改变输入的构造方式：

  A 补零到 150（06 号原设计）   —— 基线
  B 截断到 44                  —— 所有人只取前 44 个试次（最短被试的长度），没有任何补零
  C 循环填充到 150             —— 不足 150 的用自己的序列循环重复补齐，没有零值、没有平坦尾段
  D 只给长度（同款模型的元数据基线）—— 输入只是长度掩码：真实试次处为 1、补零处为 0，
                                  CNN 从中只能读到"序列有多长"

小样本下 CNN 的 AUC 随随机种子波动很大，因此每个变体用 5 个种子各跑一遍完整的留一交叉验证，
报告种子 42（与 06 号相同）的结果及 5 个种子的均值、标准差与范围；
并对种子 42 的结果给出被试层面 bootstrap 置信区间和相对基线 A 的双侧 DeLong 检验。

判读
----
  · 若 B、C 与 A 相近，且 D 接近 0.5 → 补零不是 CNN 表现的来源；
  · 若 D 明显高于 0.5 → CNN 仅凭长度就能读出类别，补零构成了泄漏通道；
  · 若 B、C 明显低于 A → A 的 AUC 有一部分来自长度。

用法（在 src/ 下，需先运行 01，并已有 02 号的 swald_features.csv 与 04 号的 predictions_all.csv）：
    python 20_cnn_padding_ablation.py
    python 20_cnn_padding_ablation.py --seeds 42      # 只跑一个种子，快速检查
"""
import argparse
import importlib.util
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from delong import delong_roc_test

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("cnn06", HERE / "06_cnn_baseline.py")
cnn06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cnn06)        # 只载入定义；06 号的 main 有 __name__ 守卫

PKL_IN = Path("../data/rt_data.pkl")
PRED_IN = Path("../results/predictions_all.csv")
SW_IN = Path("../results/features/swald_features.csv")
OUT = Path("../results/tables/table_cnn_padding_ablation.csv")
OUT_SEEDS = Path("../results/tables/cnn_padding_ablation_by_seed.csv")
SEQ_LEN = cnn06.SEQ_LEN
VARIANTS = {"A": "补零到 150（06 号原设计）", "B": "截断到最短长度", "C": "循环填充到 150", "D": "只给长度（长度掩码）"}


def build(rt_data, subjects, variant):
    seqs = [np.asarray(rt_data[s], dtype=float) for s in subjects]
    if variant == "A":
        return cnn06.to_matrix(rt_data, subjects)
    if variant == "B":
        L = min(len(q) for q in seqs)
        return np.stack([q[:L] for q in seqs])
    if variant == "C":
        return np.stack([np.resize(q, SEQ_LEN) if len(q) < SEQ_LEN else q[:SEQ_LEN] for q in seqs])
    if variant == "D":
        M = np.zeros((len(seqs), SEQ_LEN))
        for r, q in enumerate(seqs):
            M[r, :min(len(q), SEQ_LEN)] = 1.0
        return M
    raise ValueError(variant)


def loocv(M, y, base_seed):
    n = len(y)
    oof = np.zeros(n)
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        sc = StandardScaler().fit(M[tr])                       # 与 06 号相同：逐位置标准化，只在训练折拟合
        oof[i] = cnn06.train_predict(sc.transform(M[tr]), y[tr], sc.transform(M[i:i + 1]),
                                     seed=base_seed + i)[0]
    return oof


def boot_ci(y, p, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def main(seeds):
    torch.set_num_threads(1)
    with open(PKL_IN, "rb") as f:
        rt_data = pickle.load(f)["rt_data"]
    y = pd.read_csv(PRED_IN)["true_label"].values.astype(int)
    sw = pd.read_csv(SW_IN, index_col=0)
    good = sw[["v", "a", "ter", "rt_cog"]].notna().all(axis=1)
    if "converged" in sw.columns:
        good &= sw["converged"].astype(bool)
    subjects = list(sw.index[good])
    assert len(subjects) == len(y), "被试数与 04 号不一致"
    lens = np.array([len(rt_data[s]) for s in subjects])
    print(f"N = {len(y)}；不足 {SEQ_LEN} 个试次的被试 {int((lens < SEQ_LEN).sum())} 名"
          f"（老年组 {int(((lens < SEQ_LEN) & (y == 1)).sum())} 名）；最短 {lens.min()} 个试次\n")

    rows, per_seed, oof42 = [], [], {}
    for v, name in VARIANTS.items():
        M = build(rt_data, subjects, v)
        aucs = []
        for s in seeds:
            oof = loocv(M, y, s)
            auc = roc_auc_score(y, oof)
            aucs.append(auc)
            per_seed.append({"变体": f"{v} {name}", "种子": s, "AUC": round(auc, 4)})
            if s == seeds[0]:
                oof42[v] = oof
        aucs = np.array(aucs)
        lo, hi = boot_ci(y, oof42[v])
        row = {"变体": f"{v} {name}", "输入长度": M.shape[1],
               f"AUC（种子 {seeds[0]}）": round(aucs[0], 3),
               f"95% CI（种子 {seeds[0]}）": f"[{lo:.3f}, {hi:.3f}]",
               "均值（全部种子）": round(aucs.mean(), 3),
               "标准差": round(aucs.std(ddof=1), 3) if len(aucs) > 1 else np.nan,
               "范围": f"{aucs.min():.3f}–{aucs.max():.3f}"}
        rows.append(row)
        print(f"  {v} {name:16} 种子 {seeds[0]}: {aucs[0]:.3f} [{lo:.3f}, {hi:.3f}]   "
              f"{len(seeds)} 个种子：均值 {aucs.mean():.3f}，范围 {aucs.min():.3f}–{aucs.max():.3f}", flush=True)

    print(f"\n与基线 A 的双侧 DeLong 检验（种子 {seeds[0]}）：")
    for v in ("B", "C", "D"):
        a1, a2, z, p = delong_roc_test(y, oof42["A"], oof42[v], alternative="two-sided")
        rows[list(VARIANTS).index(v)]["与 A 比较的 p"] = round(p, 3)
        print(f"  A vs {v}: ΔAUC = {a1 - a2:+.3f}，z = {z:+.2f}，p = {p:.3f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    pd.DataFrame(per_seed).to_csv(OUT_SEEDS, index=False)
    print(f"\n已保存 → {OUT}\n         {OUT_SEEDS}")

    mA = rows[0]["均值（全部种子）"]; mB = rows[1]["均值（全部种子）"]
    mC = rows[2]["均值（全部种子）"]; mD = rows[3]["均值（全部种子）"]
    print("\n判读：")
    print(f"  只给长度的 D：均值 {mD:.3f} → " +
          ("CNN 仅凭长度就能读出类别，补零构成了泄漏通道" if mD >= 0.6 else
           "仅凭长度读不出明显的类别信息" if mD <= 0.55 else "长度携带少量类别信息"))
    print(f"  去掉补零的 B、C：均值 {mB:.3f}、{mC:.3f}，基线 A 为 {mA:.3f} → " +
          ("与基线相近，补零不是 CNN 表现的主要来源" if min(mB, mC) >= mA - 0.03 else
           "低于基线，A 的 AUC 有一部分可能来自长度"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1042, 2042, 3042, 4042])
    a = ap.parse_args()
    main(a.seeds)
