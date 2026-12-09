#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp_phase.py · 查表法的三种口径（自评 / 留一 / 前向）

回答一个问题：记忆里那个 0.8494 到底是信息上限，还是过拟合产物？

做法：把 64 位状态按元组分组（同一状态出现多次），用组内均值去预测组内样本。
三条口径的差别只在「评估样本有没有参与算均值」：

  A 自评   全段算组均值 → 全段评估           有泄露，偏乐观
  B 留一   每样本用其余样本算均值             无泄露，但每组样本少 → 估计方差大，偏悲观
  C 前向   前 N tick 建表 → 之后评估          无泄露，最接近线上情形

外加两件诊断：
  D 子集抖动  随机取 50% / 80% 样本建表，看上界怎么变
     —— 过拟合的标志是「样本越少上界越高」
  E 输入位   只用内部状态（后 60 列）vs 全 64 位，看输入位值多少点

用法：
  python3 exp_phase.py --state state.json --tick tick.py
  python3 exp_phase.py --state state.json --tick tick.py --train 800
"""

import argparse
import copy
import importlib.util
import json
import os
import random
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


def keys_of(X, cols):
    return [tuple(int(v) for v in r[cols]) for r in X]


def self_acc(X, Y, cols):
    """自评口径：全段算组均值，评估全段。"""
    k = keys_of(X, cols)
    N, D = Y.shape
    se = 0.0
    for key in set(k):
        idx = [i for i, kk in enumerate(k) if kk == key]
        yy = Y[idx]
        mu = yy.mean(axis=0)
        se += float(np.sum((yy - mu) ** 2))
    return 1.0 - se / (N * D)


def loo_acc(X, Y, cols):
    """留一口径：每样本用其余同状态样本算均值。"""
    k = keys_of(X, cols)
    g = defaultdict(list)
    for i, kk in enumerate(k):
        g[kk].append(i)
    N, D = Y.shape
    se = 0.0
    for key, idx in g.items():
        yy = Y[idx]
        n = len(idx)
        sm = yy.sum(axis=0)
        for j in range(n):
            mu = yy[j] if n == 1 else (sm - yy[j]) / (n - 1)
            se += float(np.sum((yy[j] - mu) ** 2))
    return 1.0 - se / (N * D)


def unbiased_acc(X, Y, cols):
    """无偏修正口径：每组用 (n-1) 归一，扣掉"样本内均值预测自己"的自偏。
    这是"给定当前快照的贝叶斯准确率"的估计。"""
    k = keys_of(X, cols)
    g = defaultdict(list)
    for i, kk in enumerate(k):
        g[kk].append(i)
    N, D = Y.shape
    ss = 0.0
    for key, idx in g.items():
        yy = Y[idx]
        n = len(idx)
        within = float(np.sum((yy - yy.mean(axis=0)) ** 2))
        ss += within if n == 1 else within / (n - 1) * n
    return 1.0 - ss / (N * D)


def fwd_acc(X, Y, cols, train_n):
    """前向口径：前 train_n 建表，之后评估；未见状态跳过并计数。"""
    tr_k = keys_of(X[:train_n], cols)
    te_k = keys_of(X[train_n:], cols)
    g = defaultdict(list)
    for i, kk in enumerate(tr_k):
        g[kk].append(i)
    mu = {kk: Y[idx].mean(axis=0) for kk, idx in g.items()}
    Yte = Y[train_n:]
    seen = miss = 0
    se = 0.0
    for i, kk in enumerate(te_k):
        if kk in mu:
            seen += 1
            se += float(np.sum((Yte[i] - mu[kk]) ** 2))
        else:
            miss += 1
    n_eval = len(te_k)
    return (1.0 - se / (n_eval * Y.shape[1])) if n_eval else float("nan"), miss, n_eval


def subset_self_acc(X, Y, cols, frac, rng):
    """子集内自评：只用子集样本建表，也只用子集样本评估。
    样本越少越虚高 —— 这是过拟合的直接证据。"""
    n = len(X)
    idx = rng.sample(range(n), max(1, int(n * frac)))
    k = keys_of(X, cols)
    g = defaultdict(list)
    for i in idx:
        g[k[i]].append(i)
    se = 0.0
    cnt = 0
    for key, ii in g.items():
        yy = Y[ii]
        mu = yy.mean(axis=0)
        se += float(np.sum((yy - mu) ** 2))
        cnt += len(ii)
    return 1.0 - se / (cnt * Y.shape[1])


def subset_full_acc(X, Y, cols, frac, rng):
    """子集建表 → 全段评估：只用子集算组均值，评估全部样本（未进表的状态跳过）。"""
    n = len(X)
    idx = rng.sample(range(n), max(1, int(n * frac)))
    k = keys_of(X, cols)
    g = defaultdict(list)
    for i in idx:
        g[k[i]].append(i)
    mu = {kk: Y[ii].mean(axis=0) for kk, ii in g.items()}
    N, D = Y.shape
    se = 0.0
    for i in range(n):
        m = mu.get(k[i])
        if m is None:
            continue
        se += float(np.sum((Y[i] - m) ** 2))
    return 1.0 - se / (N * D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--tick", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tick.py"))
    ap.add_argument("--from-tick", type=int, default=None)
    ap.add_argument("--span", type=int, default=1155)
    ap.add_argument("--train", type=int, default=800, help="前向口径的建表段长度")
    ap.add_argument("--n-input", type=int, default=4, help="tick.py 里 N_INPUT 的值")
    ap.add_argument("--trials", type=int, default=5, help="子集抖动重复次数")
    ap.add_argument("--seed", type=int, default=20261109)
    args = ap.parse_args()

    tk = load_tick_module(args.tick)
    state = json.load(open(args.state, encoding="utf-8"))
    from_tick = args.from_tick if args.from_tick is not None else state["meta"]["tick_count"]

    X, Y = collect(tk, state, from_tick, args.span)
    full = list(range(X.shape[1]))
    inner = list(range(args.n_input, X.shape[1]))

    print(f"# state={args.state} from_tick={from_tick} span={args.span} samples={len(X)}")
    print(f"# distinct_states(full)={len(set(keys_of(X, full)))}  (inner)={len(set(keys_of(X, inner)))}")

    print("\n## 口径 A/B  （全 64 位）")
    a = self_acc(X, Y, full)
    b = loo_acc(X, Y, full)
    print(f"A 自评            = {a:.6f}")
    print(f"B 留一            = {b:.6f}   (差 {a-b:+.6f})")
    a2 = unbiased_acc(X, Y, full)
    print(f"A2 无偏(n-1修正)  = {a2:.6f}   (自评偏高 {a-a2:+.6f})")

    print("\n## 口径 C  前向验证")
    c, miss, n = fwd_acc(X, Y, full, args.train)
    print(f"C 前向({args.train}建表) = {c:.6f}   未见状态 {miss}/{n}")

    print("\n## D 子集抖动（样本越少上界越高 = 过拟合特征）")
    rng = random.Random(args.seed)
    print(f"   seed={args.seed}  trials={args.trials}")
    for frac in (0.5, 0.8):
        v1 = [subset_self_acc(X, Y, full, frac, rng) for _ in range(args.trials)]
        v2 = [subset_full_acc(X, Y, full, frac, rng) for _ in range(args.trials)]
        print(f"D1 {int(frac*100)}% 子集内自评     " + " ".join(f"{v:.6f}" for v in v1)
              + f"   极差 {max(v1)-min(v1):.6f}")
        print(f"D2 {int(frac*100)}% 子集建表全段评估 " + " ".join(f"{v:.6f}" for v in v2)
              + f"   极差 {max(v2)-min(v2):.6f}")

    print("\n## E 输入位净贡献")
    ai, bi = self_acc(X, Y, inner), loo_acc(X, Y, inner)
    print(f"仅内部状态({len(set(keys_of(X,inner)))}组) 自评 {ai:.6f} | 留一 {bi:.6f}")
    print(f"全 64 位  ({len(set(keys_of(X,full)))}组) 自评 {a:.6f} | 留一 {b:.6f}")
    print(f"输入位净贡献：自评 {a-ai:+.6f} | 留一 {b-bi:+.6f}")

    print("\n## F 学习曲线（训练样本数 → 固定评估后段）")
    eval_n = len(X) - args.train
    for k in (200, 400, 600, args.train):
        if k >= args.train:
            continue
        tr_k = keys_of(X[:k], full)
        g2 = defaultdict(list)
        for i, kk in enumerate(tr_k):
            g2[kk].append(i)
        mu2 = {kk: Y[ii].mean(axis=0) for kk, ii in g2.items()}
        se = 0.0
        cnt = 0
        for i in range(args.train, len(X)):
            m = mu2.get(keys_of(X[i:i+1], full)[0])
            if m is None:
                continue
            se += float(np.sum((Y[i] - m) ** 2))
            cnt += 1
        print(f"训练 {k:>4} 样本 → 评估后 {eval_n} = {1-se/(cnt*Y.shape[1]):.6f}  (覆盖 {cnt})")


if __name__ == "__main__":
    main()
