#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp_transfer.py · 跨相位迁移实验：区分「平滑插值」与「momentum 时间上下文」

背景：0.849405（自评）到底是不是含自偏？在线 head 到底有没有占到查表的便宜？
三件事一次做完：

  1 因子对照   同一批 SS_w，只换修正因子，检查 (n+1)/(n-1) 与 LOO 的等价关系
  2 样本=总体  1155 = LCM(3,5,7,11)，检验每个相位是否恰好出现一次
  3 跨相位迁移 前 train_n 学 → 冻结 → 后段评估；查表 vs 神经 head；β 分离
  4 难度校准   评估段自身的组内方差是否比全段小（否则跨相位数字被抬高）

用法：
  python3 exp_transfer.py --state life/state.json --tick life/tick.py --n-input 4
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


def acc_with_factor(Y, g, fn):
    N, D = Y.shape
    ss = 0.0
    for _, idx in g.items():
        yy = Y[idx]
        n = len(idx)
        w = float(np.sum((yy - yy.mean(axis=0)) ** 2))
        ss += w * (1.0 if n == 1 else fn(n))
    return 1.0 - ss / (N * D)


def fwd_acc(X, Y, train_n):
    k, _ = groups_of(X)
    g = defaultdict(list)
    for i, kk in enumerate(k[:train_n]):
        g[kk].append(i)
    mu = {kk: Y[v].mean(axis=0) for kk, v in g.items()}
    D = Y.shape[1]
    se = 0.0
    miss = 0
    n_eval = len(k) - train_n
    for i, kk in enumerate(k[train_n:]):
        if kk in mu:
            se += float(np.sum((Y[train_n + i] - mu[kk]) ** 2))
        else:
            miss += 1
    return 1.0 - se / (n_eval * D), miss


def online_fwd(tk, state, from_tick, span, train_n, freeze_body=True):
    s = copy.deepcopy(state)
    oh, ob = tk.LR_HEAD, tk.LR_BODY
    if freeze_body:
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
    a = np.array(accs)
    return a[:max(0, train_n - 1)].mean(), a[train_n:].mean()


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def offline_fwd(state, X, Y, train_n, lr, beta):
    """离线 head：前 train_n 在线学习（可带 momentum）→ 冻结 → 后段评估。"""
    h0 = state["head"]
    a_ = np.array(h0["W1"], dtype=float).T.copy()
    b_ = np.array(h0["b1"], dtype=float).copy()
    c_ = np.array(h0["V"], dtype=float).T.copy()
    d_ = np.array(h0["b2"], dtype=float).copy()
    mA = np.zeros_like(a_)
    mb = np.zeros_like(b_)
    mC = np.zeros_like(c_)
    md = np.zeros_like(d_)
    for t in range(train_n):
        x = X[t][None, :]
        h = _sig(x @ a_ + b_)
        p = _sig(h @ c_ + d_)
        dd = (Y[t] - p[0])[None, :]
        dV = h.T @ dd
        db2 = dd[0]
        dh = (dd @ c_.T) * h * (1.0 - h)
        dW1 = x.T @ dh
        db1 = dh[0]
        mA = beta * mA + dW1
        mb = beta * mb + db1
        mC = beta * mC + dV
        md = beta * md + db2
        a_ += lr * mA
        b_ += lr * mb
        c_ += lr * mC
        d_ += lr * md
    D = Y.shape[1]
    se = 0.0
    for t in range(train_n, len(X)):
        x = X[t][None, :]
        h = _sig(x @ a_ + b_)
        p = _sig(h @ c_ + d_)
        se += float(np.sum((Y[t] - p[0]) ** 2))
    return 1.0 - se / ((len(X) - train_n) * D)


def ideal_self(Y, g, lo, hi):
    """给定段内、用段内组均值预测段内的理想准确率（= 该段的难度基准）。"""
    D = Y.shape[1]
    se = 0.0
    cnt = 0
    for _, idx in g.items():
        v = [i for i in idx if lo <= i < hi]
        if len(v) < 2:
            continue
        yy = Y[v]
        se += float(np.sum((yy - yy.mean(axis=0)) ** 2))
        cnt += len(v)
    return (1.0 - se / (cnt * D)) if cnt else float("nan"), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--tick", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tick.py"))
    ap.add_argument("--from-tick", type=int, default=None)
    ap.add_argument("--span", type=int, default=1155)
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--n-input", type=int, default=4)
    args = ap.parse_args()

    tk = load_tick_module(args.tick)
    state = json.load(open(args.state, encoding="utf-8"))
    from_tick = args.from_tick if args.from_tick is not None else state["meta"]["tick_count"]
    X, Y = collect(tk, state, from_tick, args.span)
    k, g = groups_of(X)
    N, D = Y.shape
    ns = [len(v) for v in g.values()]

    print(f"# state={args.state} from_tick={from_tick} span={args.span} samples={N}")
    print(f"# distinct_states={len(g)}  n: min={min(ns)} max={max(ns)} mean={np.mean(ns):.3f}  dim={D}")

    # ---- 1 因子对照 ----
    print("\n## 1 因子对照（同一批 SS_w，只换修正因子）")
    facs = [
        ("A  自评            因子 1", lambda n: 1.0),
        ("A2 (n-1) 归一      n/(n-1)", lambda n: n / (n - 1)),
        ("A3 新样本 n 估计   (n+1)/(n-1)", lambda n: (n + 1) / (n - 1)),
        ("A4 留一等价        n^2/(n-1)^2", lambda n: n * n / (n - 1) ** 2),
    ]
    for name, fn in facs:
        print(f"  {name:<32} = {acc_with_factor(Y, g, fn):.6f}")
    print("  A4 与 exp_phase.py 的 B 留一应逐位相同 —— 这是公式层面的等价，不是巧合")

    # ---- 2 样本 vs 总体 ----
    print("\n## 2 样本 vs 总体")
    ticks = list(range(from_tick + 1, from_tick + 1 + args.span))
    print(f"  样本数 {N} / 不同相位 {len(set(ticks))}  → 每个相位出现 {N/len(set(ticks)):.0f} 次")
    print("  若 span == LCM(env periods)，样本即为完整周期总体，不存在抽样偏差")

    # ---- 3 跨相位迁移 ----
    print("\n## 3 跨相位迁移（前 train 学 → 冻结 → 后段评估）")
    print(f"{'train':>6} {'查表':>10} {'head':>10} {'差':>8} {'未见表':>6}")
    rows = []
    for tn in (400, 600, 800, 900, 1000):
        c, miss = fwd_acc(X, Y, tn)
        _, ev = online_fwd(tk, state, from_tick, args.span, tn)
        rows.append((tn, c, ev))
        print(f"{tn:>6} {c:>10.6f} {ev:>10.6f} {ev-c:>+8.4f} {miss:>6}")

    # ---- 3b beta 分离 ----
    print(f"\n## 3b 分离：优势来自平滑插值还是 momentum（train={args.train}）")
    print(f"{'lr':>8} " + " ".join(f"{'b='+str(b):>9}" for b in (0.0, 0.9, 0.99, 0.999)))
    for lr in (0.0005, 0.002, 0.008):
        vals = [offline_fwd(state, X, Y, args.train, lr, b) for b in (0.0, 0.9, 0.99, 0.999)]
        print(f"{lr:>8} " + " ".join(f"{v:>9.6f}" for v in vals))

    # ---- 4 难度校准 ----
    print("\n## 4 评估段难度校准")
    a_full, c_full = ideal_self(Y, g, 0, N)
    a_tail, c_tail = ideal_self(Y, g, args.train, N)
    a_head, c_head = ideal_self(Y, g, 0, args.train)
    print(f"  全段理想自评   {a_full:.6f} (n={c_full})")
    print(f"  前段 {args.train:<5}理想自评 {a_head:.6f} (n={c_head})")
    print(f"  后段 {N-args.train:<5}理想自评 {a_tail:.6f} (n={c_tail})")
    gap = a_tail - a_full
    print(f"  评估段比全段容易 {gap:+.6f} → 跨相位数字应下调同量再与全段口径比较")
    c, _ = fwd_acc(X, Y, args.train)
    _, ev = online_fwd(tk, state, from_tick, args.span, args.train)
    print(f"  校准后：查表 {c-gap:.6f} ｜ head {ev-gap:.6f} ｜ 差 {ev-c:+.4f}")
    print(f"  与该段理想的距离：查表 {c-a_tail:+.6f} ｜ head {ev-a_tail:+.6f}")


if __name__ == "__main__":
    main()
