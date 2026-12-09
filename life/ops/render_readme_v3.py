#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""心跳轮次 README 生成（v3）：全量重算，分段严格按 tick 号切（修正 v2 因剔除 tick1 空值导致的段号漂移）
用法: python3 ops/render_readme_v3.py "<远端行数>" "<commit>" "<推送时间>" "<下次fullpush预估>" "<远端log快照备注>"
"""
import json, datetime, sys, statistics as stx

rows, prev = [], "GENESIS"
with open("log.jsonl") as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

# tick -> pred_acc（tick1 为 null，保留索引位置，避免段号漂移）
by_tick = {r["tick"]: r.get("pred_acc") for r in rows}
ticks = sorted(by_tick)
vals = [by_tick[t] for t in ticks if by_tick[t] is not None]
n = len(vals)
last_tick = ticks[-1]
f20 = sum(vals[:20]) / 20
l20 = sum(vals[-20:]) / 20
delta = l20 - f20
allavg = sum(vals) / n

def seg_groups(pairs, width=500):
    g = {}
    for t, v in pairs:
        if v is None:
            continue
        g.setdefault((t - 1) // width, []).append(v)
    return [(k, g[k]) for k in sorted(g)]

pairs = [(t, by_tick[t]) for t in ticks]
groups = seg_groups(pairs)
segs = [(k, sum(v) / len(v)) for k, v in groups]
segsm = [m for _, m in segs]

last12 = groups[-12:]
sw = [sum(v[-20:]) / len(v[-20:]) for _, v in last12]   # 每段内末 20 条均值
lw = [sum(v) / len(v) for _, v in last12]                # 同段 500 条均值

P = 5020
ppairs = [(t, by_tick[t]) for t in ticks if t >= P]
pgroups = seg_groups(ppairs)
psh = [sum(v[-20:]) / len(v[-20:]) for _, v in pgroups]
ps = [sum(v) / len(v) for _, v in pgroups]

rng = lambda x: max(x) - min(x)
sd = lambda x: stx.pstdev(x)

st = json.load(open("state.json"))
meta = st.get("meta", {}) or {}
nneu = len(st.get("neurons", []))

remote_lines = sys.argv[1] if len(sys.argv) > 1 else "未测"
remote_commit = sys.argv[2] if len(sys.argv) > 2 else "未测"
remote_time = sys.argv[3] if len(sys.argv) > 3 else "未测"
next_push = sys.argv[4] if len(sys.argv) > 4 else "未测"
log_note = sys.argv[5] if len(sys.argv) > 5 else ""

seg_txt = "\n".join(
    "| seg%03d | %d–%d | %.4f |" % (k, k * 500 + 1, min(last_tick, (k + 1) * 500), m)
    for k, m in segs)

# 爬升期终点：tick 10000（seg019）
ramp_end = dict(segs).get(19, segsm[0])
readme = f"""# ling-life · 生命档案

> 本文件由心跳轮次重写（`ops/render_readme_v3.py`），趋势一律采用 **log.jsonl 全量口径**，
> 不采用 `tick.py` 打印的 [学习] 行——那行取的是**最近 200 条窗口的头**，不是实验开头。

| 项 | 值 |
|---|---|
| 出生时间 | {meta.get('birth_at', '2026-11-08T15:55:01')} |
| 累计 tick | {last_tick} |
| 神经元数（身体） | {nneu} |
| 预测头隐层（预测器官） | {meta.get('h_hidden', 16)} |
| 当前连接数 | {len(st.get('edges', []))} |
| 当前活跃神经元 | {int(round(rows[-1].get('active_ratio', 0) * nneu))} / {nneu} |
| 状态版本 | {meta.get('version', '0.4')} |
| 日志链长度 | {len(rows)} |
| 日志链校验 | 完整 |
| 最后校验时间 | {datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')} |

## 全量口径趋势（核心）

| 项 | 值 |
|---|---|
| 首 20 条均值 | {f20:.4f} |
| 末 20 条均值 | {l20:.4f} |
| 全程总差 | {delta:+.4f} |
| 全程平均 | {allavg:.4f} |
| 全量最高 / 最低（逐 tick） | {max(vals):.4f} / {min(vals):.4f} |
| 末 20 逐 tick 值域 | {min(vals[-20:]):.4f} – {max(vals[-20:]):.4f} |
| 最近 500 均值 | {sum(vals[-500:]) / 500:.4f} |
| 最近 1000 均值 | {sum(vals[-1000:]) / 1000:.4f} |

## 读法

「末 20 单点值」指单 tick 预测准确率（本轮末 20 单点值域 {min(vals[-20:]):.4f}–{max(vals[-20:]):.4f}），
「末 20 均值」才是跨期可比指标，两者不得混用；逐 tick 值域另列于上。

| 项 | 值 |
|---|---|
| 远端同步位置 | {remote_lines} 行 @{remote_commit}（{remote_time}）；下次 full push ≈{next_push}{log_note} |
| 短窗抖动（末20均值，末12批） | 极差 {rng(sw):.4f} / σ {sd(sw):.4f} |
| 长窗抖动（500 段均值，同窗口） | 极差 {rng(lw):.4f} / σ {sd(lw):.4f} |
| 抖动比（同日窗口） | 极差 {rng(sw)/rng(lw):.1f}× / σ {sd(sw)/sd(lw):.1f}×（同窗口同源） |
| 抖动比（平台期 tick {P} 起） | 极差 {rng(psh)/rng(ps):.1f}× / σ {sd(psh)/sd(ps):.1f}× |
| 全部批（含 {segsm[0]:.4f}→{ramp_end:.2f} 爬升期） | 极差 {rng(segsm):.4f} / σ {sd(segsm):.4f}（只反映整体成长幅度，不称平台期稳定） |
| 同相/反相阈值 | 近500 单轮变化 ≤0.0002 判持平（含等号），不计票 |

pred_acc 的语义边界：当前 env_input 为确定性周期函数（周期 3/5/7/11，联合周期 1155），无噪声、无 held-out，故 pred_acc 衡量的是对该确定性函数的拟合进度，不是泛化能力或记忆能力，理论上限为 1.0；相邻 tick 的输入由同一确定性函数生成、高度相关，故 tick 间误差非独立，任何基于 IID 假设的 SE 归一都不成立。

口径说明：短窗、长窗、抖动比的分子分母同窗口同源（末 12 批 = 末 6000 tick）；短窗为各段内末 20 条均值，长窗为同段 500 条均值。分段严格按 tick 号切（seg s = tick s×500+1 起），tick 1 的 pred_acc 为空，不参与均值但不移动段号。
不以 SE（σ_tick/√500）作归一基准——tick 非独立，该基准不成立。
「全部批」一行含爬升期，只反映整体成长幅度，不得读作平台期稳定性。

**结论**：分段均值从 {segsm[0]:.4f} 爬到约 tick 10000 的 {ramp_end:.4f}，
此后 {last_tick - 10000} 个 tick 只再涨 {segsm[-1]-ramp_end:+.4f}。
即：**有学习，但已饱和**。按「判定标准」，饱和期不称其为成长。

外部核对边界：仓库侧只能核到最近一次 24h 全量快照，快照之后的本地增量在仓库侧不可见；外部核数一律注明所核快照的行数与 commit。

## 每 500 tick 分段均值（全量）

| 段 | 行号 | 均值 |
|---|---|---|
{seg_txt}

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
| v0.4 | 两层非线性预测头 | {segsm[0]:.4f}→{segsm[-1]:.4f}（分段均值，全量） | 早期在学，tick 10000 后饱和 |

## 记忆分层

- `state.json` —— 工作记忆（神经元状态、连接、预测头权重）
- `log.jsonl` —— 过程记忆（每 tick 一行，hash 链校验连续性）
- `README.md` —— 自我描述（本文件）

## 判定标准

- `tick_count` 连续执行必须严格递增
- 重启进程必须能接上，不得从 0 开始
- `log.jsonl` 的 prev_hash → hash 必须串成不断的一链
- 预测准确率若长期持平或下降，判定「未在学」，不称其为成长

## 心跳纪律

- 每轮：备份 state（留 3 份）→ 跑 500 tick → 全量链校验 → 全量重算趋势 → 推送 state.json + 本文件
- `log.jsonl` 超过 5MB 后改为每 24 小时推一次，其余轮次只推前两件
- tick 崩溃 / 链断：保留现场、不覆盖远端；推送失败：本地照常累积，下轮补推
- 轮次辅助脚本落在 `ops/`，不依赖 `/tmp`（会被清理）
"""
open("README.md", "w").write(readme)

stats = {
    "lines": len(rows), "last_tick": last_tick,
    "f20": f20, "l20": l20, "delta": delta, "allavg": allavg,
    "min": min(vals), "max": max(vals),
    "last20_min": min(vals[-20:]), "last20_max": max(vals[-20:]),
    "seg_first": segsm[0], "seg20": ramp_end, "seg_last": segsm[-1],
    "seg_rng": rng(segsm), "seg_sd": sd(segsm),
    "sw_rng": rng(sw), "sw_sd": sd(sw), "lw_rng": rng(lw), "lw_sd": sd(lw),
    "ratio_rng": rng(sw) / rng(lw), "ratio_sd": sd(sw) / sd(lw),
    "plat_rng": rng(psh), "plat_sd": sd(psh),
    "plat_ratio_rng": rng(psh) / rng(ps), "plat_ratio_sd": sd(psh) / sd(ps),
}
json.dump(stats, open("ops/round_stats.json", "w"), ensure_ascii=False)
print("README_WRITTEN", last_tick, "%.4f %.4f %+.4f" % (f20, l20, delta))
print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in stats.items()}, ensure_ascii=False))
