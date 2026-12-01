#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
18 核对 k 扫描的解释：逐次重复的交叉表（对应 14 号 B 级，表 3.3 / NHSJS 版表 S4）

疑点
----
论文对 k = 1.0 一行的解释是：k 与 γ 联合估计时，k 的估计值会漂到 1 以上，
密度在支撑下界处由"有限"转为"趋零"，γ 因而被从上界释放（触上界率 45% 而非理论的 100%）。
但同一张表里，k = 0.8 一行 k 的估计均值为 1.067（也大于 1），γ 的触上界率却高达 97.5%。
按均值看，二者相互矛盾。均值可能被少数极端的 k 估计值拉高（k 的上限是 20），
所以要看**逐次重复**："k 估计 ≤ 1"与"γ 触及上界"是否一一对应。

做法
----
完全复用 14 号的 one_run 与随机数流（同种子、同调用顺序）：
  1. 先按 14 号的顺序推进 A 级（k = 2.0，6 个注入水平 × reps）的随机数状态，结果丢弃；
     默认只重放随机数抽取、不做拟合（拟合用的是独立子种子，不消耗主随机数流），因此很快；
  2. 再逐次重放 B 级（固定 1% 污染，k = 0.8、1.0、1.5、2.0、3.0），记录每次重复的
     γ 估计、k 估计、是否触上界、实际注入的污染数；
  3. 先把聚合值与 results/tables/table_crossmodel_ksweep.csv 逐项比对，确认重放无误，
     再输出交叉表。只有默认的 --reps 400 与 --seed 20260821 才能与该表比对。

判据
----
对 k = 0.8 与 k = 1.0：若 P(触上界 | k 估计 ≤ 1) 很高、P(触上界 | k 估计 > 1) 很低，
则论文的解释在逐次层面成立，均值 1.067 只是被少数极端值拉高；否则须修改该段解释。

用法
----
    python 18_ksweep_crosstab.py                  # 默认 400 次重复，可与 14 号输出逐项比对
    python 18_ksweep_crosstab.py --exact-replay   # A 级也完整拟合一遍（慢，仅在比对不通过时用）
    python 18_ksweep_crosstab.py --reps 20        # 快速通路检查，不可与已发表的表比对

不需要任何外部数据（路径 A）。须与 14_crossmodel_weibull.py、weibull3.py 放在同一目录。
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("xm14", HERE / "14_crossmodel_weibull.py")
xm14 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xm14)          # 14 号的 main 有 __name__ 守卫，这里只载入定义

REF = Path("../results/tables/table_crossmodel_ksweep.csv")
OUT_REP = Path("../results/tables/ksweep_per_rep.csv")
OUT_TAB = Path("../results/tables/table_ksweep_crosstab.csv")
OUT_BIN = Path("../results/tables/table_ksweep_bins.csv")
FOCUS_K = (0.8, 1.0, 1.5)


def advance_only(p_contam, k, rng):
    """按 14 号 one_run 的顺序消耗随机数，但不拟合（拟合用独立子种子，不影响主随机数流）。"""
    xm14.sample_weibull3(xm14.TRUE_GAMMA, xm14.TRUE_LAM, k, xm14.N_TRIALS, rng)
    mask = rng.random(xm14.N_TRIALS) < p_contam
    n_inj = int(mask.sum())
    if n_inj:
        rng.uniform(xm14.CONTAM_LO, xm14.CONTAM_HI, n_inj)
    rng.integers(1 << 30)


def replay(reps, seed, exact):
    rng = np.random.default_rng(seed)
    for p in xm14.LEVELS:                                   # A 级：只为推进随机数状态
        for _ in range(reps):
            if exact:
                xm14.one_run(p, 2.0, rng)
            else:
                advance_only(p, 2.0, rng)
    recs = []
    for k in xm14.K_GRID:                                   # B 级：逐次记录
        for i in range(reps):
            r = xm14.one_run(0.01, k, rng)
            recs.append({"k 真值": k, "重复": i, "gamma 估计": r["gamma"],
                         "距上界_ms": r["dist_ms"], "触上界": bool(r["hit_upper"]),
                         "触下界": bool(r["hit_lower"]), "lam 估计": r["lam"],
                         "k 估计": r["k"], "实际注入数": r["n_inj"]})
    return pd.DataFrame(recs)


def check_against_published(df, reps, seed):
    if reps != 400 or seed != 20260821:
        print("（非默认 reps/seed，跳过与已发表表格的比对）\n")
        return True
    if not REF.exists():
        print(f"（未找到 {REF}，跳过比对）\n")
        return True
    ref = pd.read_csv(REF)
    ok_all = True
    print("重放核对（与 table_crossmodel_ksweep.csv 逐项比对）：")
    for _, row in ref.iterrows():
        d = df[df["k 真值"] == row["形状 k"]]
        mine = (round(d["gamma 估计"].mean(), 4),
                f"{d['触上界'].mean() * 100:.1f}%",
                round(d["k 估计"].mean(), 3))
        pub = (row["gamma 估计"], row["触及上界"], row["k 估计"])
        ok = abs(mine[0] - pub[0]) < 6e-5 and mine[1] == pub[1] and abs(mine[2] - pub[2]) < 6e-4
        ok_all &= ok
        print(f"  k={row['形状 k']:<4} 重放 gamma={mine[0]:.4f} 触上界={mine[1]:>6} k̂ 均值={mine[2]:.3f}"
              f"   已发表 {pub[0]:.4f} {pub[1]:>6} {pub[2]:.3f}  {'✓' if ok else '✗'}")
    print("  → " + ("重放与已发表结果一致" if ok_all else
                    "★ 不一致：请改用 --exact-replay 重跑；若仍不一致，说明 14 号代码或环境已变") + "\n")
    return ok_all


def crosstab(df):
    rows = []
    for k in FOCUS_K:
        d = df[df["k 真值"] == k]
        le1 = d["k 估计"] <= 1.0
        hit = d["触上界"]
        n_le, n_gt = int(le1.sum()), int((~le1).sum())
        p_hit_le = hit[le1].mean() if n_le else np.nan
        p_hit_gt = hit[~le1].mean() if n_gt else np.nan
        q = np.percentile(d["k 估计"], [5, 25, 50, 75, 95])
        rows.append({
            "k 真值": k, "重复数": len(d),
            "k̂ 均值": round(d["k 估计"].mean(), 3), "k̂ 中位数": round(q[2], 3),
            "k̂ 5/25/75/95 百分位": " / ".join(f"{x:.2f}" for x in (q[0], q[1], q[3], q[4])),
            "k̂≤1 且触上界": int((le1 & hit).sum()), "k̂≤1 未触上界": int((le1 & ~hit).sum()),
            "k̂>1 且触上界": int((~le1 & hit).sum()), "k̂>1 未触上界": int((~le1 & ~hit).sum()),
            "P(触上界|k̂≤1)": None if np.isnan(p_hit_le) else round(p_hit_le, 3),
            "P(触上界|k̂>1)": None if np.isnan(p_hit_gt) else round(p_hit_gt, 3),
            "未注入污染的重复占比": f"{(d['实际注入数'] == 0).mean() * 100:.0f}%",
            "触上界率（全部）": f"{hit.mean() * 100:.1f}%",
        })
    return pd.DataFrame(rows)


K_BINS = [0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, np.inf]


def by_bins(df):
    """按 k 估计值分段的触上界率，并按是否实际注入污染拆分；用于定位开关的实际位置。"""
    rows = []
    for k in FOCUS_K:
        d = df[df["k 真值"] == k].copy()
        d["k̂ 区间"] = pd.cut(d["k 估计"], K_BINS).astype(str)
        for b, g in d.groupby("k̂ 区间", sort=False):
            rows.append({"k 真值": k, "分组": f"k̂ ∈ {b}", "重复数": len(g),
                         "触上界率": round(g["触上界"].mean() * 100, 1),
                         "_lo": g["k 估计"].min()})
        for inj, g in d.groupby(d["实际注入数"] > 0):
            rows.append({"k 真值": k, "分组": "有注入" if inj else "未注入", "重复数": len(g),
                         "触上界率": round(g["触上界"].mean() * 100, 1),
                         "k̂ 中位数": round(g["k 估计"].median(), 3), "_lo": 99 + inj})
    out = pd.DataFrame(rows).sort_values(["k 真值", "_lo"]).drop(columns="_lo")
    return out


def main(reps, seed, exact):
    print(f"重放 14 号：A 级 {len(xm14.LEVELS)}×{reps} 次（{'完整拟合' if exact else '只推进随机数'}），"
          f"B 级 {len(xm14.K_GRID)}×{reps} 次（逐次记录）……\n")
    df = replay(reps, seed, exact)
    check_against_published(df, reps, seed)

    OUT_REP.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_REP, index=False)
    tab = crosstab(df)
    tab.to_csv(OUT_TAB, index=False)

    print("逐次交叉表（固定 1% 污染）：")
    for _, r in tab.iterrows():
        print(f"\n  k 真值 = {r['k 真值']}   k̂ 均值 {r['k̂ 均值']:.3f}，中位数 {r['k̂ 中位数']:.3f}，"
              f"5/25/75/95 百分位 {r['k̂ 5/25/75/95 百分位']}")
        print(f"               触上界   未触上界")
        print(f"    k̂ ≤ 1   {r['k̂≤1 且触上界']:7d}  {r['k̂≤1 未触上界']:8d}   "
              f"P(触上界) = {r['P(触上界|k̂≤1)']}")
        print(f"    k̂ > 1   {r['k̂>1 且触上界']:7d}  {r['k̂>1 未触上界']:8d}   "
              f"P(触上界) = {r['P(触上界|k̂>1)']}")
        print(f"    未注入污染的重复占比 {r['未注入污染的重复占比']}；全部重复触上界率 {r['触上界率（全部）']}")

    bins = by_bins(df)
    bins.to_csv(OUT_BIN, index=False)
    print("\n按 k 估计值分段的触上界率（定位开关的实际位置），以及按是否注入拆分：")
    for k in FOCUS_K:
        print(f"\n  k 真值 = {k}")
        for _, r in bins[bins["k 真值"] == k].iterrows():
            extra = f"，k̂ 中位数 {r['k̂ 中位数']:.3f}" if pd.notna(r.get("k̂ 中位数")) else ""
            print(f"    {r['分组']:<18} 重复 {r['重复数']:4d}  触上界率 {r['触上界率']:5.1f}%{extra}")

    print(f"\n已保存 → {OUT_REP}\n         {OUT_TAB}\n         {OUT_BIN}")

    print("\n判据（论文对 k = 1.0 一行的解释是否在逐次层面成立）：")
    good = True
    for k in (0.8, 1.0):
        r = tab[tab["k 真值"] == k].iloc[0]
        a, b = r["P(触上界|k̂≤1)"], r["P(触上界|k̂>1)"]
        ok = (a is not None and a >= 0.9) and (b is None or b <= 0.1)
        good &= ok
        print(f"  k = {k}：P(触上界|k̂≤1) = {a}，P(触上界|k̂>1) = {b} → "
              f"{'与解释一致' if ok else '★ 与解释不一致'}")
    print("  → " + ("解释成立：触上界几乎只发生在 k̂ ≤ 1 的重复里；k = 0.8 行的均值 1.067 "
                    "是被少数 k̂ 很大的重复拉高的，论文可补一句并改报中位数。"
                    if good else
                    "解释不成立或不完整：触上界与 k̂ 是否大于 1 并不一一对应，"
                    "论文 k = 1.0 一段需要改写（例如改用其他量刻画开关，或只陈述现象）。"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20260821)
    ap.add_argument("--exact-replay", action="store_true")
    a = ap.parse_args()
    main(a.reps, a.seed, a.exact_replay)
