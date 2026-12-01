#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
21 真实数据上的“污染率单独基线”

论文的第一条建议是：对每个可能与标签相关的元数据，用下游同款模型单独做一次基线。
本脚本把这条建议用在污染率上：

  特征   —— 每名被试 150–250 ms 之间的试次占比（即被 250 ms 阈值剔除的“抢跑”比例）
  模型   —— 与 SWald 路线完全相同：逻辑回归，留一交叉验证，标准化在折内完成
  输出   —— AUC、被试层面 bootstrap 95% 置信区间（2,000 次）、
            标签置换检验的单侧 p 值（1,000 次，H_A：AUC 高于随机）

另给出两项真实数据上的机制核对（描述性，不做多重比较校正）：
  · 污染率与 150 ms 口径下 T_er 估计值的 Spearman 相关；
  · 污染率与“剔除极快试次后 T_er 的变化量”（T_er(250 ms) − T_er(150 ms)）的 Spearman 相关。

用法（在 src/ 下，需已按 data/README.md 下载原始数据）：
    python 21_contamination_rate_baseline.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from swald import fit_swald

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("_prep", HERE / "01_preprocess.py")
_prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prep)                 # 只取列名配置，01 号的 main 有 __name__ 守卫

DATA_IN = Path("../data/ratcliff_vanunu_2022.csv")
OUT = Path("../results/tables/table_contamination_baseline.csv")
OUT_SUBJ = Path("../results/tables/contamination_rate_by_subject.csv")
LO, HI, RT_MAX = 0.150, 0.250, 4.0
N_BOOT, N_PERM, SEED = 2000, 1000, 42


def loocv_auc(X, y):
    """与 09 号 SWald 路线相同：逻辑回归，留一交叉验证，标准化只在训练折拟合。"""
    n = len(y)
    oof = np.zeros(n)
    for i in range(n):
        tr = np.delete(np.arange(n), i)
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        oof[i] = clf.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    return roc_auc_score(y, oof), oof


def boot_ci(y, p, rng):
    out = []
    while len(out) < N_BOOT:
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def main():
    raw = pd.read_csv(DATA_IN)
    raw = raw[raw[_prep.COL_CONDITION] == _prep.VAL_ONECHOICE].copy()
    raw["rt"] = raw[_prep.COL_RT].astype(float) / (1000.0 if _prep.RT_UNIT == "ms" else 1.0)
    raw = raw[(raw.rt >= LO) & (raw.rt <= RT_MAX)]
    raw["label"] = (raw[_prep.COL_AGE] == _prep.VAL_OLD).astype(int)

    anon = _prep.anon_ids(raw[_prep.COL_SUBJECT].unique())   # 输出文件只用匿名序号
    rows = []
    for s, g in raw.groupby(_prep.COL_SUBJECT):
        rt = g.rt.values
        fast = (rt < HI).sum()
        f150 = fit_swald(rt)
        f250 = fit_swald(rt[rt >= HI])
        rows.append(dict(subject=anon[s], label=int(g.label.iloc[0]), n_trials=len(rt), n_fast=int(fast),
                         rate=fast / len(rt), ter_150=f150["t_er"], ter_250=f250["t_er"]))
    S = pd.DataFrame(rows)
    y = S.label.values

    print(f"N = {len(S)}（老年 {y.sum()}）")
    for lab, name in ((0, "年轻组"), (1, "老年组")):
        d = S[S.label == lab]
        print(f"  {name}：极快试次 {d.n_fast.sum()} 个，平均污染率 {100 * d.rate.mean():.2f}%，"
              f"至少有 1 个极快试次的被试 {int((d.n_fast > 0).sum())}/{len(d)}")

    # 前提核对：污染率本身是否与类别相关（不经任何模型）
    auc_raw = roc_auc_score(y, S.rate)
    p_mw = stats.mannwhitneyu(S.rate[y == 1], S.rate[y == 0], alternative="two-sided").pvalue
    any_o, any_y = int((S.n_fast[y == 1] > 0).sum()), int((S.n_fast[y == 0] > 0).sum())
    p_fisher = stats.fisher_exact([[any_o, (y == 1).sum() - any_o], [any_y, (y == 0).sum() - any_y]])[1]
    print(f"\n前提核对（不经模型）：污染率区分两组的 AUC = {auc_raw:.3f}，Mann–Whitney p = {p_mw:.4f}；"
          f"有极快试次的被试 老年 {any_o}/{(y == 1).sum()} 对 年轻 {any_y}/{(y == 0).sum()}，Fisher p = {p_fisher:.4f}")

    rng = np.random.default_rng(SEED)
    auc, oof = loocv_auc(S[["rate"]].values, y)
    lo, hi = boot_ci(y, oof, rng)
    null = np.array([loocv_auc(S[["rate"]].values, rng.permutation(y))[0] for _ in range(N_PERM)])
    p_perm = (1 + (null >= auc).sum()) / (1 + N_PERM)
    print(f"\n污染率单独基线（逻辑回归，LOOCV）：AUC = {auc:.3f}，95% CI [{lo:.3f}, {hi:.3f}]，"
          f"置换检验 p = {p_perm:.3f}（{N_PERM} 次；置换分布均值 {null.mean():.3f}）")

    r1, p1 = stats.spearmanr(S.rate, S.ter_150)
    dter = S.ter_250 - S.ter_150
    r2, p2 = stats.spearmanr(S.rate, dter)
    print("\n机制核对（Spearman，描述性）：")
    print(f"  污染率 vs 150 ms 下的 T_er：rho = {r1:+.2f}，p = {p1:.4f}")
    print(f"  污染率 vs 剔除后 T_er 的变化量：rho = {r2:+.2f}，p = {p2:.4f}")
    has = S.n_fast > 0
    print(f"  有极快试次的被试：T_er 由 {S.ter_150[has].mean():.3f} s 变为 {S.ter_250[has].mean():.3f} s（n = {has.sum()}）；"
          f"没有的：{S.ter_150[~has].mean():.3f} s 变为 {S.ter_250[~has].mean():.3f} s（n = {(~has).sum()}）")
    # 上面两个相关系数主要来自“有 / 没有极快试次”的分组差异（没有极快试次者 ΔT_er 恒为 0），
    # 因此再在有极快试次的被试内部单独看剂量关系
    r3, p3 = stats.spearmanr(S.rate[has], S.ter_150[has])
    print(f"  仅在有极快试次的被试内部：污染率 vs 150 ms 下的 T_er，rho = {r3:+.2f}，p = {p3:.4f}（n = {has.sum()}）")
    low = S.ter_150 < 0.1
    print(f"  150 ms 下 T_er < 0.1 s 的被试：有极快试次者 {int((low & has).sum())}/{has.sum()}，"
          f"没有者 {int((low & ~has).sum())}/{(~has).sum()}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"特征": "污染率（150–250 ms 试次占比）", "不经模型的 AUC": round(auc_raw, 3),
                   "Mann-Whitney p": round(p_mw, 4), "Fisher p（有无极快试次）": round(p_fisher, 4),
                   "模型": "逻辑回归 LOOCV", "AUC": round(auc, 3),
                   "95% CI": f"[{lo:.3f}, {hi:.3f}]", "置换检验 p": round(p_perm, 3),
                   "rho(污染率, T_er 150ms)": round(r1, 2), "p_rho1": round(p1, 4),
                   "rho(污染率, ΔT_er)": round(r2, 2), "p_rho2": round(p2, 4)}]).to_csv(OUT, index=False)
    S.round(4).to_csv(OUT_SUBJ, index=False)
    print(f"\n已保存 → {OUT}\n         {OUT_SUBJ}")


if __name__ == "__main__":
    main()
