#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp_online.py · 三种协议的口径钉死：离线样本内 / 在线一步预测 / 跨相位前向

为什么需要这个脚本：同一个 head 在不同协议下有三个数——
  · 离线重放（拟合 1155 样本后评估）       ≈ 0.8492
  · 真在线（边学边评，一步预测）            ≈ 0.8354
  · 跨相位（前 N 学，冻结后评估剩余）       ≈ 0.8468
混用就会得出"突破上界"或"只是追上"这种相反结论。三种都是真的，只是赛道不同。

同时回答两个具体问题：
  1 后段 355 个评估样本，理想自评为什么按 n=353 算（哪 2 个被剔除、为什么）
  2 固定评估段时，查表与 head 的收敛曲线（验证"估计效率"而非"信息量"）

用法：
  python3 exp_online.py --state life/state.json --tick life/tick.py --n-input 4
"""

import argparse
import copy
import importlib.util
import json
import os
from collections import defaultdict

import numpy as np


def load_tick_module(p):
    spec = importlib.util.spec_from_file_location("tickmod", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def collect(tk, state, from_tick, span):
    old = tk.LR_HEAD
    tk.LR_HEAD = 0.0
    try:
        s = copy.deepcopy(state)
        X, Y = [], []
        for t in range(from_tick + 1, from_tick + 1 + span):
            tk.step(s, t)
            X.append([n["s"] for n in s["neurons"]])
            Y.append(tk.env_input(t + 1))
    finally:
        tk.LR_HEAD = old
    return np.array(X, dtype=float), np.array(Y, dtype=float)


def groups_of(X):
    k = [tuple(int(v) for v in r) for r in X]
    g = defaultdict(list)
    for i, kk in enumerate(k):
        g[kk].append(i)
    return k, g


def online_acc(tk, state, from_tick, span):
    """真在线：head 一直学，acc 对应一步预测。返回逐 tick 序列。"""
    s = copy.deepcopy(state)
    ob = tk.LR_BODY
    tk.LR_BODY = 0.0
    accs = []
    try:
        for t in range(from_tick + 1, from_tick + 1 + span):
            r = tk.step(s, t)
            if r["pred_acc"] is not None:
                accs.append(r["pred_acc"])
    finally:
        tk.LR_BODY = ob
    return np.array(accs)


def frozen_fwd(tk, state, from_tick, span, train_n, eval_n):
    """跨相位：学 train_n → 冻结 head → 只取最后 eval_n 个 tick 的 acc（评估段位置固定）。"""
    s = copy.deepcopy(state)
    oh, ob = tk.LR_HEAD, tk.LR_BODY
    tk.LR_BODY = 0.0
    accs = []
    try:
        for t in range(from_tick + 1, from_tick + 1 + span):
            if t == from_tick + 1 + train_n:
                tk.LR_HEAD = 0.0
            r = tk.step(s, t)
            if r["pred_acc"] is not None:
                accs.append(r["pred_acc"])
    finally:
        tk.LR_HEAD, tk.LR_BODY = oh, ob
    return np.array(accs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--tick", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tick.py"))
    ap.add_argument("--from-tick", type=int, default=None)
    ap.add_argument("--span", type=int, default=1155)
    ap.add_argument("--eval-tail", type=int, default=155, help="固定评估段长度（不重叠）")
    ap.add_argument("--n-input", type=int, default=4)
    args = ap.parse_args()

    tk = load_tick_module(args.tick)
    state = json.load(open(args.state, encoding="utf-8"))
    from_tick = args.from_tick if args.from_tick is not None else state["meta"]["tick_count"]
    X, Y = collect(tk, state, from_tick, args.span)
    k, g = groups_of(X)
    N, D = Y.shape
    TE = args.eval_tail

    print(f"# samples={N} distinct={len(g)} eval_tail={TE}")

    # ---- 1 后段理想自评少 2 个样本的来源 ----
    lo = N - TE
    cnt = defaultdict(int)
    for i in range(lo, N):
        cnt[k[i]] += 1
    solo = [kk for kk, c in cnt.items() if c == 1]
    print(f"\n## 1 后段 {TE} 个样本里，段内只出现 1 次的组：{len(solo)} 个")
    for kk in solo:
        pos = g[kk]
        print(f"   组 {sum(kk)}：全段 {len(pos)} 个位置 {pos}，后段只有 {[i for i in pos if i >= lo]}")
    print(f"   这些组段内 n=1，无组内方差可算 → 剔除 {len(solo)} 个，剩 {TE - len(solo)}")

    # ---- 2 固定评估段的收敛曲线 ----
    def table_fwd(train_n):
        gg = defaultdict(list)
        for i, kk in enumerate(k[:train_n]):
            gg[kk].append(i)
        mu = {kk: Y[v].mean(axis=0) for kk, v in gg.items()}
        se = 0.0
        for i in range(N - TE, N):
            if k[i] in mu:
                se += float(np.sum((Y[i] - mu[k[i]]) ** 2))
        return 1.0 - se / (TE * D)

    print(f"\n## 2 评估段固定为最后 {TE} 个，train 递增（互不重叠）")
    print(f"{'train':>6} {'每状态n':>8} {'查表':>10} {'head':>10} {'差':>8}")
    for tn in (200, 400, 600, 800, 1000):
        if tn > N - TE:
            print(f"{tn:>6}   跳过：train+eval={tn+TE} > span={N}，建表段会与评估段重叠")
            continue
        n_per = tn / len(g)
        a = table_fwd(tn)
        accs = frozen_fwd(tk, state, from_tick, N, tn, TE)
        b = accs[N - TE:].mean()
        print(f"{tn:>6} {n_per:>8.1f} {a:>10.6f} {b:>10.6f} {b-a:>+8.4f}")

    # ---- 3 三种协议并列 ----
    print("\n## 3 三种协议并列（同一个 head，三个数）")
    acc_all = online_acc(tk, state, from_tick, args.span)
    gg = defaultdict(list)
    for i, kk in enumerate(k):
        gg[kk].append(i)
    se = sum(float(np.sum((Y[v] - Y[v].mean(axis=0)) ** 2)) for v in gg.values())
    offline_table = 1.0 - se / (N * D)
    print(f"  离线样本内  查表 {offline_table:.6f} ｜ head(全程学全程评) {acc_all.mean():.6f} ｜ 末200 {acc_all[-200:].mean():.6f}")
    # 滚动查表（在线估计：每 tick 只用已见样本算组均值）
    acc_run = np.full(N, np.nan)
    seen = defaultdict(list)
    for i in range(N):
        m = seen[k[i]]
        if m:
            mu = np.mean(m, axis=0)
            acc_run[i] = 1.0 - float(np.sum((Y[i] - mu) ** 2)) / D
        seen[k[i]].append(Y[i])
    tail = slice(N - TE, N)
    run_tail = np.nanmean(acc_run[tail])
    head_tail = acc_all[tail].mean()
    print(f"  在线一步    滚动查表(后{TE}) {run_tail:.6f} ｜ head(后{TE}) {head_tail:.6f} ｜ 差 {head_tail-run_tail:+.4f}")
    print(f"              滚动查表全段 {np.nanmean(acc_run):.6f}（前段无历史，被低估）")
    print("  → 在线赛道 head 领先；离线完全覆盖赛道查表领先。两条都是真的。")
    print("\n  注意：之前报的 head 0.849209 是离线重放（拟合 1155 后评估）口径，不是真在线。")


if __name__ == "__main__":
    main()
