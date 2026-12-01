#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
17 稳健性检验：a 与 T_er 存在个体间变异时，泄漏通道是否仍然成立

背景
----
11 号（表 4.1 / NHSJS 版表 1）与 16 号（表 4.3 / NHSJS 版表 2）的合成被试中，a = 1.2、
T_er = 0.30 s 对**所有被试**是同一个常数：两组之间没有差异，组内个体之间也没有差异。
于是组间 Cohen's d 的分母只剩估计误差，伪效应 d = −1.00 与 AUC_zero = 0.730 可能被放大。
审稿人很可能问：真实人群里 a 与 T_er 个体差异很大，伪效应还在吗？

做法
----
沿用 16 号的设计（SWald；30 对 29 名合成被试；每人 175 试次；v 的构造 d = −0.65；
150 ms 口径；LOOCV 逻辑回归，标准化在折内），唯一改动是给 a 与 T_er 加上**个体间
变异**，且两组的变异分布完全相同（因此真值的组间差仍为零）：

    a_i    ~ N(1.2,  (f · 0.58 · 1.2)^2)，下限截为 0.3
    T_er_i ~ N(0.30, (f · 0.117)^2)    ，下限截为 0.10 s

参考标准差取自真实数据 250 ms 主分析的 SWald 拟合（results/features/swald_features.csv）
的组内合并标准差：a 为 1.145（变异系数 0.58，按变异系数换算到仿真的 a = 1.2），
T_er 为 0.117 s（秒为物理单位，直接沿用绝对量）。拟合值同时含估计误差与残余污染，
是真实个体差异的**上限**，所以 f = 1.0 是对泄漏最不利的一端；f 默认取 0、0.5、1.0。
f = 0 即 16 号的原设计，用作对照（随机数流不同，数值会有蒙特卡洛波动）。

判据（每个 f 分别给出）
----------------------
  1. 差异污染下，真值为零的 T_er 与 a，其 d 的 2.5–97.5 百分位区间是否不含 0；
  2. 差异污染下，仅用 {a, T_er} 的 AUC 区间下界是否高于 0.5；
  3. 同污染对照下，上述两项是否都不成立（排除"污染本身"而非"污染率差"的解释）。

用法
----
    python 17_between_subject_variability.py                 # 完整 200 次重复（单进程约 1 小时量级）
    python 17_between_subject_variability.py --jobs 8        # 多进程；结果与单进程逐位相同
    python 17_between_subject_variability.py --reps 5        # 快速通路检查，输出不可用于结论
    python 17_between_subject_variability.py --fractions 0 0.25 0.5 1.0

不需要任何外部数据（路径 A）。每次重复使用由主种子派生的独立子种子，
因此结果与 --jobs 取值无关。
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from swald import fit_swald

OUT = Path("../results/tables/table_between_subject_var.csv")

TRUE_A, TRUE_TER = 1.2, 0.30          # 两组的总体均值相同
V_MEAN, V_SD, V_D = 3.0, 1.0, -0.65   # 唯一的真实组间差异
N_YOUNG, N_OLD = 30, 29
N_TRIALS = 175
CONTAM_LO, CONTAM_HI = 0.150, 0.250
RATE_Y, RATE_O = 0.0023, 0.0097
THRESH, RT_MAX = 0.150, 4.0

# 参考个体间标准差（见文件头说明）
REF_CV_A = 0.58       # a：组内合并 SD 1.145 / 均值 1.97
REF_SD_TER = 0.117    # T_er：组内合并 SD，单位秒
A_MIN, TER_MIN = 0.3, 0.10

CONFIGS = [("干净（0%／0%）",               0.0,    0.0),
           ("差异污染 0.23%／0.97%",         RATE_Y, RATE_O),
           ("同污染 0.97%／0.97%（对照）",   RATE_O, RATE_O)]


def cohens_d(young, old):
    """返回 (老年 − 年轻) 方向的 d，分母为合并标准差，与论文一致。"""
    n1, n2 = len(young), len(old)
    s = np.sqrt(((n1 - 1) * np.var(young, ddof=1) + (n2 - 1) * np.var(old, ddof=1))
                / (n1 + n2 - 2))
    return (np.mean(old) - np.mean(young)) / s if s > 0 else np.nan


def draw_group(n, v_mean, frac, rng):
    v = np.clip(rng.normal(v_mean, V_SD, n), 0.3, None)
    a = np.clip(rng.normal(TRUE_A, frac * REF_CV_A * TRUE_A, n), A_MIN, None)
    ter = np.clip(rng.normal(TRUE_TER, frac * REF_SD_TER, n), TER_MIN, None)
    return v, a, ter


def one_subject(v, a, ter, p, rng):
    t = ter + rng.wald(a / v, a ** 2, size=N_TRIALS)       # 与 16 号相同的参数化（扩散系数 1）
    m = rng.random(N_TRIALS) < p
    k = int(m.sum())
    if k:
        t[m] = rng.uniform(CONTAM_LO, CONTAM_HI, k)
    t = t[(t >= THRESH) & (t <= RT_MAX)]
    if len(t) < 20:
        return None
    r = fit_swald(t, seed=int(rng.integers(1 << 30)))
    return [r["v"], r["a"], r["t_er"]]


def loocv_auc(X, y):
    """留一交叉验证 AUC；标准化与拟合均在折内完成（与 16 号相同）。"""
    n = len(y)
    oof = np.empty(n)
    for i in range(n):
        tr = np.ones(n, bool)
        tr[i] = False
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        oof[i] = clf.predict_proba(sc.transform(X[i:i + 1]))[0, 1]
    return roc_auc_score(y, oof)


def one_rep(task):
    frac, py, po, seed_seq = task
    rng = np.random.default_rng(seed_seq)
    vy, ay, ty = draw_group(N_YOUNG, V_MEAN - V_D * 0.5 * V_SD, frac, rng)
    vo, ao, to = draw_group(N_OLD, V_MEAN + V_D * 0.5 * V_SD, frac, rng)
    Y = [r for r in (one_subject(v, a, t, py, rng) for v, a, t in zip(vy, ay, ty)) if r]
    O = [r for r in (one_subject(v, a, t, po, rng) for v, a, t in zip(vo, ao, to)) if r]
    if len(Y) < 10 or len(O) < 10:
        return None
    Y, O = np.array(Y), np.array(O)
    X = np.vstack([Y, O])
    y = np.r_[np.zeros(len(Y), int), np.ones(len(O), int)]
    d = [cohens_d(Y[:, j], O[:, j]) for j in range(3)]                 # v, a, T_er
    auc = [loocv_auc(X, y), loocv_auc(X[:, [1, 2]], y), loocv_auc(X[:, [0]], y)]
    return d + auc


def fmt(x, signed):
    m, lo, hi = np.nanmean(x), *np.nanpercentile(x, [2.5, 97.5])
    f = "{:+.2f}" if signed else "{:.3f}"
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]", lo, hi


def main(reps, seed, jobs, fractions):
    root = np.random.SeedSequence(seed)
    cells = [(f, name, py, po) for f in fractions for name, py, po in CONFIGS]
    cell_seeds = root.spawn(len(cells))
    print(f"每格 {reps} 次重复，{N_YOUNG}+{N_OLD} 名合成被试、各 {N_TRIALS} 试次，"
          f"{int(THRESH * 1000)} ms 口径；进程数 {jobs}\n")

    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    rows = []
    t0 = time.time()
    try:
        for (f, name, py, po), cs in zip(cells, cell_seeds):
            tasks = [(f, py, po, s) for s in cs.spawn(reps)]
            it = pool.map(one_rep, tasks, chunksize=max(1, reps // (4 * jobs))) if pool \
                else map(one_rep, tasks)
            res = np.array([r for r in it if r is not None], dtype=float)
            cell = {"SD 比例 f": f,
                    "a 个体 SD": round(f * REF_CV_A * TRUE_A, 3),
                    "T_er 个体 SD (s)": round(f * REF_SD_TER, 3),
                    "污染配置": name, "有效重复": len(res)}
            for j, tag in enumerate(["v 的 d", "a 的 d", "T_er 的 d"]):
                s, lo, hi = fmt(res[:, j], True)
                cell[tag] = s
                cell["_" + tag + "_excl0"] = bool(lo > 0 or hi < 0)
            for j, tag in enumerate(["AUC{v,a,T_er}", "AUC{a,T_er}", "AUC{v}"], start=3):
                s, lo, hi = fmt(res[:, j], False)
                cell[tag] = s
                if tag == "AUC{a,T_er}":
                    cell["_zero_lo"] = float(lo)
            rows.append(cell)
            print(f"  f={f:<4} {name:22} n={len(res):3}  "
                  f"T_er d {cell['T_er 的 d']:22} a d {cell['a 的 d']:22} "
                  f"AUC{{a,T_er}} {cell['AUC{a,T_er}']}   ({time.time() - t0:5.0f} s)", flush=True)
    finally:
        if pool:
            pool.shutdown()

    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\n已保存 → {OUT}")

    print("\n判据（真值为零的 a 与 T_er）：")
    for f in fractions:
        diff = [r for r in rows if r["SD 比例 f"] == f and r["污染配置"].startswith("差异")][0]
        ctrl = [r for r in rows if r["SD 比例 f"] == f and r["污染配置"].startswith("同污染")][0]
        c1 = diff["_T_er 的 d_excl0"] or diff["_a 的 d_excl0"]
        c2 = diff["_zero_lo"] > 0.5
        c3 = not (ctrl["_T_er 的 d_excl0"] or ctrl["_a 的 d_excl0"]) and ctrl["_zero_lo"] <= 0.5
        if c1 and c2 and c3:
            verdict = "泄漏仍成立（伪效应与 AUC 抬升都在，对照为阴性）"
        elif c1 or c2:
            verdict = "泄漏减弱：只有部分判据成立，论文应据此调整措辞"
        else:
            verdict = "★ 泄漏在该个体差异水平下不再显著，须在局限中说明"
        print(f"  f = {f:<4}  伪效应区间不含 0：{'是' if c1 else '否'}；"
              f"AUC{{a,T_er}} 下界 {diff['_zero_lo']:.3f} > 0.5：{'是' if c2 else '否'}；"
              f"对照为阴性：{'是' if c3 else '否'}  → {verdict}")
    print("\n注：f = 0 即 16 号的原设计，可与表 4.3（NHSJS 版表 2）比对；"
          "11 号按真实长度抽样，故 d 与表 4.1 只会近似、不会逐位一致。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    a = ap.parse_args()
    main(a.reps, a.seed, max(1, a.jobs), a.fractions)
