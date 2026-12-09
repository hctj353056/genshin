#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ling-life · 最小持续存在体  v0.4
========================================
演进史（三代失败，全部记录，不粉饰）

v0.1  predictor = 每输入位一个标量滑动平均
      → 学到的是边缘概率，pred_acc 卡在 0.7668 不动，是统计不是学习

v0.2  predictor = 线性上下文预测（64 位状态 → 4 位输出，delta rule）
      环境信号用雪崩散列生成
      → pred_acc 0.7547 → 0.7352，不升反降
        诊断：环境不可预测，等于给模型随机标签。这是设计错误，不是模型无能

v0.3  v0.2 + 可学信号（周期 3/5/7/11 叠加）
      → 1000 tick，0.8111 → 0.8158，基本持平
        诊断：单一线性层无法同时拟合多周期相位，容量不足

v0.4  预测头加一层非线性（H=16，隐层约 1100 参数）
      → 本次验证目标：pred_acc 是否出现可辨认的上升曲线

结构说明：
  64 个二值神经元（极性 + 动态阈值 + 稀疏连接 + 结构演化）构成「身体」，
  负责把环境信号编码成可区分的历史状态；
  H=16 的两层预测头构成「预测器官」，负责从状态里读出下一刻。

  参数总量约 1100，纯 CPU，1000 tick 在秒级完成。
  这不是「堆算力」，是把非线性放在了必须放的地方。

三条硬约束不变：
  1. 进程无隐藏状态——一切只靠 state.json
  2. 每 tick 追加一行 hash 链日志，断链即视为损坏
  3. fitness = 预测误差最小化（自监督，不读外部评价）

用法：
  python3 tick.py --init --ticks 1000
  python3 tick.py --ticks 500
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
STATE_PATH = BASE / "state.json"
LOG_PATH = BASE / "log.jsonl"
README_PATH = BASE / "README.md"

N_NEURONS = 64
DENSITY = 0.10
N_INPUT = 4
N_OUTPUT = 4
KA = 1.0
H_HIDDEN = 16
LR_HEAD = 0.08
LR_BODY = 0.01

PERIODS = (3, 5, 7, 11)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def short_hash(obj):
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def sigmoid(x):
    if x < -30:
        return 0.0
    if x > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def env_input(tick_no):
    """有结构的环境：4 个输入位各按 3/5/7/11 周期翻转。
    联合周期 1155，背不下来，但规律在。"""
    return [1 if (tick_no % p) < (p // 2) else 0 for p in PERIODS]


# ---------------------------------------------------------------- 出生

def birth(rng=None):
    rng = rng or random.Random()
    seed = rng.randrange(0, 2 ** 31)
    r = random.Random(seed)

    neurons = []
    for i in range(N_NEURONS):
        neurons.append({
            "id": i,
            "s": r.randint(0, 1),
            "p": 1 if r.random() < 0.5 else -1,
            "k": 0.5,
            "is_input": i < N_INPUT,
            "is_output": i >= N_NEURONS - N_OUTPUT,
        })

    edges = []
    for i in range(N_NEURONS):
        for j in range(N_NEURONS):
            if i != j and r.random() < DENSITY:
                edges.append([i, j, round(r.uniform(-1.0, 1.0), 4)])

    head = {
        "W1": [[round(r.uniform(-0.05, 0.05), 4) for _ in range(N_NEURONS)]
               for _ in range(H_HIDDEN)],
        "b1": [0.0] * H_HIDDEN,
        "V": [[round(r.uniform(-0.05, 0.05), 4) for _ in range(H_HIDDEN)]
              for _ in range(N_INPUT)],
        "b2": [0.0] * N_INPUT,
    }

    return {
        "meta": {
            "birth_at": now_iso(),
            "tick_count": 0,
            "generation": 0,
            "n_neurons": N_NEURONS,
            "h_hidden": H_HIDDEN,
            "seed": seed,
            "version": "0.4",
        },
        "neurons": neurons,
        "edges": edges,
        "head": head,
        "pending": None,
        "fitness_trace": [],
        "last_log_hash": "GENESIS",
    }


def head_l2(head):
    tot = 0.0
    for key in ("W1", "V"):
        for row in head[key]:
            for v in row:
                tot += v * v
    for key in ("b1", "b2"):
        for v in head[key]:
            tot += v * v
    return math.sqrt(tot)


# ---------------------------------------------------------------- 单步

def step(state, tick_no):
    neurons = state["neurons"]
    edges = state["edges"]
    head = state["head"]
    pending = state["pending"]
    inp = env_input(tick_no)

    acc = None
    h0 = head_l2(head)

    # ---- 1. 结算上一 tick 的预测，并在线回传误差
    if pending is not None:
        px = pending["x"]
        ph = pending["h"]
        pp = pending["pred"]
        sq = 0.0
        dh = [0.0] * H_HIDDEN

        for j in range(N_INPUT):
            err = inp[j] - pp[j]
            sq += err * err
            rowV = head["V"][j]
            for h in range(H_HIDDEN):
                dh[h] += err * rowV[h]
                rowV[h] = round(rowV[h] + LR_HEAD * err * ph[h], 6)
            head["b2"][j] = round(head["b2"][j] + LR_HEAD * err, 6)

        # 隐层误差反传（sigmoid 导数 = h*(1-h)）
        for h in range(H_HIDDEN):
            e = dh[h] * ph[h] * (1.0 - ph[h])
            rowW = head["W1"][h]
            for i in range(N_NEURONS):
                if px[i]:
                    rowW[i] = round(rowW[i] + LR_HEAD * e * px[i], 6)
            head["b1"][h] = round(head["b1"][h] + LR_HEAD * e, 6)

        pred_err = sq / N_INPUT
        acc = 1.0 - pred_err

    # ---- 2. 注入输入神经元
    for j in range(N_INPUT):
        neurons[j]["s"] = inp[j]

    # ---- 3. 神经元状态更新（二值 + 极性 + 动态阈值）
    raw = [0.0] * N_NEURONS
    for (i, j, w) in edges:
        if neurons[j]["s"] == 1:
            raw[i] += w

    for i in range(N_NEURONS):
        if neurons[i]["is_input"]:
            continue
        theta = (neurons[i]["k"] + 1.0 / N_NEURONS) * KA
        z = neurons[i]["p"] * raw[i]
        neurons[i]["s"] = 1 if z > theta else 0

    # ---- 4. 结构演化
    lr = LR_BODY * ((acc or 0.5) - 0.5) * 2.0
    active_edges = 0
    sat_active = 0
    near_active = 0
    for e in edges:
        (i, j, w) = e
        if neurons[j]["s"] == 1 and neurons[i]["s"] == 1:
            active_edges += 1
            aw = abs(w)
            if aw >= 0.9999:
                sat_active += 1
            if aw < 0.02:
                near_active += 1
            e[2] = round(max(-1.0, min(1.0, w + lr)), 4)

    kept = [e for e in edges if abs(e[2]) >= 0.005]
    trimmed = len(edges) - len(kept)
    edges = kept

    r = random.Random(tick_no * 7919 + state["meta"]["tick_count"])
    active = [n["id"] for n in neurons if n["s"] == 1]
    target_edges = int(N_NEURONS * N_NEURONS * DENSITY)
    new_edges = 0
    tries = 0
    while len(edges) < target_edges and tries < 200 and active:
        tries += 1
        i = r.choice(range(N_NEURONS))
        j = r.choice(active)
        if i == j or any(e[0] == i and e[1] == j for e in edges):
            continue
        edges.append([i, j, round(r.uniform(-0.15, 0.15), 4)])
        new_edges += 1

    state["edges"] = edges

    # ---- 5. 用「现在」预测「下一刻」，挂起等结算
    x = [n["s"] for n in neurons]
    h_vec = []
    for h in range(H_HIDDEN):
        z = head["b1"][h]
        rowW = head["W1"][h]
        for i in range(N_NEURONS):
            if x[i]:
                z += rowW[i]
        h_vec.append(round(sigmoid(z), 6))

    pred = []
    for j in range(N_INPUT):
        z = head["b2"][j]
        rowV = head["V"][j]
        for h in range(H_HIDDEN):
            z += rowV[h] * h_vec[h]
        pred.append(round(sigmoid(z), 6))

    state["head"] = head
    state["pending"] = {"x": x, "h": h_vec, "pred": pred}

    # ---- 6. 统计
    active_cnt = sum(n["s"] for n in neurons)
    abs_w = [abs(e[2]) for e in edges]
    state["meta"]["tick_count"] += 1
    if acc is not None:
        state["fitness_trace"] = (state["fitness_trace"] + [round(acc, 6)])[-200:]

    return {
        "tick": state["meta"]["tick_count"],
        "at": now_iso(),
        "active_ratio": round(active_cnt / N_NEURONS, 4),
        "edge_count": len(edges),
        "trimmed": trimmed,
        "new_edges": new_edges,
        "pred_acc": None if acc is None else round(acc, 6),
        "min_abs_w": round(min(abs_w), 4) if abs_w else 0.0,
        "near_thresh": sum(1 for w in abs_w if w < 0.02),
        "clamped": sum(1 for w in abs_w if w >= 0.9999),
        "head_l2_delta": round(head_l2(head) - h0, 6),
        "active_edges": active_edges,
        "sat_active": sat_active,
        "near_active": near_active,
    }


# ---------------------------------------------------------------- 持久化

def load_state():
    if not STATE_PATH.exists():
        return None
    with open(STATE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state):
    tmp = STATE_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, STATE_PATH)


def append_log(record, prev_hash):
    rec = dict(record)
    rec["prev_hash"] = prev_hash
    rec["hash"] = short_hash(rec)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
    return rec["hash"]


def verify_chain(log_path=LOG_PATH):
    if not log_path.exists():
        return False, None, 0, "日志不存在"
    prev = "GENESIS"
    n = 0
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            n += 1
            rec = json.loads(line)
            if rec.get("prev_hash") != prev:
                return False, rec.get("tick"), n, f"第 {n} 行 prev_hash 断裂"
            calc = short_hash({k: v for k, v in rec.items() if k != "hash"})
            if rec.get("hash") != calc:
                return False, rec.get("tick"), n, f"第 {n} 行 hash 与内容不符"
            prev = rec["hash"]
    return True, None, n, "链完整"


def write_readme(state, log_len, chain_ok):
    meta = state["meta"]
    tr = state["fitness_trace"]
    n = len(tr)
    early = sum(tr[:20]) / len(tr[:20]) if tr else 0.0
    late = sum(tr[-20:]) / len(tr[-20:]) if tr else 0.0
    allavg = sum(tr) / n if n else 0.0
    active = sum(x["s"] for x in state["neurons"])
    delta = late - early
    if delta > 0.05:
        trend = f"上升（+{delta:.4f}）"
    elif delta > 0.01:
        trend = f"弱上升（+{delta:.4f}）"
    elif abs(delta) <= 0.01:
        trend = f"持平（{delta:+.4f}）"
    else:
        trend = f"下降（{delta:.4f}）"

    text = f"""# ling-life · 生命档案

> 本文件由 `tick.py` 每次运行自动重写。

| 项 | 值 |
|---|---|
| 出生时间 | {meta['birth_at']} |
| 累计 tick | {meta['tick_count']} |
| 神经元数（身体） | {meta['n_neurons']} |
| 预测头隐层（预测器官） | {meta['h_hidden']} |
| 当前连接数 | {len(state['edges'])} |
| 当前活跃神经元 | {active} / {meta['n_neurons']} |
| 预测准确率 前 20 tick | {early:.4f} |
| 预测准确率 最近 20 tick | {late:.4f} |
| 学习趋势 | {trend} |
| 全程平均 | {allavg:.4f} |
| 日志链长度 | {log_len} |
| 日志链校验 | {'完整' if chain_ok else '异常'} |
| 状态版本 | {meta['version']} |

## fitness 定义

预测误差最小化。每 tick 用当前 64 个二值神经元状态作特征，经 H=16 隐层
预测下一 tick 的 4 位环境输入；误差用反向传播在线更新预测头权重。
自监督，不读任何外部评价，因此不存在「学怎么讨好评分者」的路径。

## 四代演进（失败都留着）

| 版本 | 结构 | 结果 | 结论 |
|---|---|---|---|
| v0.1 | 每输入位一个标量 | 0.7668 持平 | 统计不是学习 |
| v0.2 | 线性上下文 + 随机信号 | 0.7547→0.7352 | 环境不可学，我设计错了 |
| v0.3 | 线性上下文 + 周期信号 | 0.8111→0.8158 | 单层容量不够 |
| v0.4 | 两层非线性预测头 | 见上表 | 待判 |

## 记忆分层

- `state.json` —— 工作记忆（神经元状态、连接、预测头权重）
- `log.jsonl` —— 过程记忆（每 tick 一行，hash 链校验连续性）
- `README.md` —— 自我描述（本文件）

## 判定标准

- `tick_count` 连续执行必须严格递增
- 重启进程必须能接上，不得从 0 开始
- `log.jsonl` 的 prev_hash → hash 必须串成不断的一链
- 预测准确率若长期持平或下降，判定「未在学」，不称其为成长
"""
    with open(README_PATH, "w", encoding="utf-8") as f:
        f.write(text)


# ---------------------------------------------------------------- 入口

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--init", action="store_true")
    args = ap.parse_args()

    state = None if args.init else load_state()
    if state is None:
        state = birth()
        if STATE_PATH.exists():
            bak = STATE_PATH.with_name(f"state.bak.{int(time.time())}.json")
            STATE_PATH.replace(bak)
            print(f"[出生] 旧 state 备份到 {bak.name}")
        print(f"[出生] seed={state['meta']['seed']} neurons={N_NEURONS} "
              f"hidden={H_HIDDEN} edges={len(state['edges'])} 版本={state['meta']['version']}")
        prev = "GENESIS"
    else:
        prev = state["meta"].get("last_log_hash", "GENESIS")
        print(f"[续跑] tick={state['meta']['tick_count']} "
              f"edges={len(state['edges'])} 版本={state['meta']['version']}")

    start = state["meta"]["tick_count"]
    for k in range(args.ticks):
        rec = step(state, start + k + 1)
        prev = append_log(rec, prev)
        state["meta"]["last_log_hash"] = prev
        save_state(state)

    log_len = sum(1 for _ in open(LOG_PATH, "r", encoding="utf-8")) if LOG_PATH.exists() else 0
    ok, break_at, n, msg = verify_chain()
    write_readme(state, log_len, ok)

    tr = state["fitness_trace"]
    e20 = tr[:20]
    l20 = tr[-20:]
    print(f"[完成] tick={state['meta']['tick_count']} edges={len(state['edges'])} log={log_len} 行")
    if tr:
        print(f"[学习] 前20={sum(e20)/len(e20):.4f}  最近20={sum(l20)/len(l20):.4f}  "
              f"差值={sum(l20)/len(l20) - sum(e20)/len(e20):+.4f}")
    print(f"[链] {'完整' if ok else '异常 → ' + msg}  最后 hash={state['meta']['last_log_hash']}")


if __name__ == "__main__":
    main()
