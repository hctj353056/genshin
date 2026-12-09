#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
exp_beta.py · β / 重复周期 / 起点相位 的可复现实验

目的：让 52095865、52096416 两轮 Gitee 争论里出现的每一个数字都能被别人重跑。

协议（与 tick.py 的在线单步不同，本脚本是离线回放）：
  1. 从 state.json 深拷贝一份，把 LR_HEAD 冻结为 0.0
     —— 冻结是为了让状态序列只由 body 决定，不受 head 训练进程影响
  2. 从 --from-tick（默认 state 里的 tick_count）起跑 --span（默认 1155 = LCM(3,5,7,11)）tick
     每 tick 记录 X = 64 位神经元状态，Y = 下一 tick 的 env_input
  3. 把 (X, Y) 重复 R 遍拼成长序列，按样本逐条做 momentum SGD
     m = β·m + g ;  w = w + lr·m
  4. 统计：全段均值、第 R 周期末段均值、首达给定精度所需 tick（115 tick 滑动窗）

用法：
  python3 exp_beta.py --state state.json --tick tick.py
  python3 exp_beta.py --state state.json --tick tick.py --from-tick 5000 --repeat 64
  python3 exp_beta.py --state state.json --tick tick.py --betas 0.995,0.997,0.999,0.9995
"""

import argparse
import copy
import importlib.util
import json
import os
import sys

import numpy as np


def load_tick_module(tick_path):
    spec = importlib.util.spec_from_file_location("tickmod", tick_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def collect(tk, state, from_tick, span):
    """冻结 head，回放 span tick，收集状态序列与下一 tick 的目标。"""
    old_lr = tk.LR_HEAD
    tk.LR_HEAD = 0.0
    try:
        s = copy.deepcopy(state)
        X, Y = [], []
        for t in range(from_tick + 1, from_tick + 1 + span):
            tk.step(s, t)
            X.append([n["s"] for n in s["neurons"]])
            Y.append(tk.env_input(t + 1))
    finally:
        tk.LR_HEAD = old_lr
    return np.array(X, dtype=float), np.array(Y, dtype=float)


def run(tk, X, Y, head0, lr, beta, repeat):
    """重复 repeat 遍后做 momentum SGD，返回每步 accuracy 序列。"""
    Xc = np.vstack([X] * repeat)
    Yc = np.vstack([Y] * repeat)
    epochs, n_in = Xc.shape[0], Xc.shape[1]

    a_ = np.array(head0["W1"], dtype=float).T.copy()   # (n_in, H)
    b_ = np.array(head0["b1"], dtype=float).copy()
    c_ = np.array(head0["V"], dtype=float).T.copy()    # (H, n_out)
    d_ = np.array(head0["b2"], dtype=float).copy()

    mW = np.zeros_like(a_); mb = np.zeros_like(b_)
    mV = np.zeros_like(c_); mb2 = np.zeros_like(d_)

    acc = np.empty(epochs)
    for t in range(epochs):
        x = Xc[t][None, :]
        h = sig(x @ a_ + b_)
        p = sig(h @ c_ + d_)
        acc[t] = 1.0 - np.mean((Yc[t] - p[0]) ** 2)
        dd = (Yc[t] - p[0])[None, :]
        dV = h.T @ dd
        db2 = dd[0]
        dh = (dd @ c_.T) * h * (1.0 - h)
        dW1 = x.T @ dh
        db1 = dh[0]
        mW = beta * mW + dW1
        mb = beta * mb + db1
        mV = beta * mV + dV
        mb2 = beta * mb2 + db2
        a_ += lr * mW; b_ += lr * mb; c_ += lr * mV; d_ += lr * mb2
    return acc


def first_reach(acc, thr, window=115):
    """首次 115 tick 滑动窗均值 >= thr 时所用的 tick 数；未达到返回 None。"""
    if len(acc) < window:
        return None
    k = np.convolve(acc, np.ones(window) / window, mode="valid")
    idx = np.where(k >= thr)[0]
    return int(idx[0] + window) if len(idx) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="state.json")
    ap.add_argument("--tick", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "tick.py"))
    ap.add_argument("--from-tick", type=int, default=None, help="起点 tick，默认取 state 里的 tick_count")
    ap.add_argument("--span", type=int, default=1155, help="回放长度，1155 = LCM(3,5,7,11)")
    ap.add_argument("--repeat", type=int, default=8, help="重复周期数 R")
    ap.add_argument("--lr", type=float, default=0.0005)
    ap.add_argument("--betas", default="0.99,0.995,0.997,0.999,0.9995,0.9998,0.9999")
    ap.add_argument("--thresholds", default="0.8480,0.8490,0.8491")
    args = ap.parse_args()

    tk = load_tick_module(args.tick)
    state = json.load(open(args.state, encoding="utf-8"))
    from_tick = args.from_tick if args.from_tick is not None else state["meta"]["tick_count"]

    print(f"# state      : {args.state} (tick_count={state['meta']['tick_count']})")
    print(f"# from_tick  : {from_tick}   span={args.span}   R={args.repeat}   lr={args.lr}")
    X, Y = collect(tk, state, from_tick, args.span)
    print(f"# samples    : {X.shape[0]}   distinct_states={len({tuple(int(v) for v in r) for r in X})}")

    betas = [float(b) for b in args.betas.split(",")]
    thrs = [float(t) for t in args.thresholds.split(",")]

    hdr = f"{'beta':>8} | {'mean':>9} | " + " | ".join(f"R{r}end".rjust(9) for r in (8, 16, 32, 64) if r <= args.repeat)
    hdr += " | " + " | ".join(f"reach{t:.4f}".rjust(11) for t in thrs)
    print(hdr)
    print("-" * len(hdr))

    for beta in betas:
        acc = run(tk, X, Y, state["head"], args.lr, beta, args.repeat)
        mark = args.repeat
        seg_end = [float(np.mean(acc[(r - 1) * args.span: r * args.span]))
                   for r in (8, 16, 32, 64) if r <= mark]
        row = f"{beta:>8} | {float(np.mean(acc)):>9.6f} | " + " | ".join(f"{v:>9.6f}" for v in seg_end)
        row += " | " + " | ".join(str(first_reach(acc, t)).rjust(11) for t in thrs)
        print(row)


if __name__ == "__main__":
    main()
