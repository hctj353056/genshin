#!/usr/bin/env python3
"""按行数切片复算 life/log.jsonl 的五项指标（口径：pred_acc 非空值）。

用法: python3 recheck_metrics.py [行数,...]    默认 129500,133000,当前末行
输出: 近500 均值 / 全程均 / 末20 均值 / 近500 极值 / 末20 极值 / 活跃神经元(x/64) / 末行 tick+hash
约定: 任何极值必须同时标明窗口（灵镜 52518790 指出 52513558 把末20 极值挂在近500 名下）。
"""
import json, sys

LOG = "/home/user/Doubao/chats/410531413770242/life/log.jsonl"

def load(path=LOG):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows

def stats(rows, n):
    sub = rows[:n]
    v = [r["pred_acc"] for r in sub if r.get("pred_acc") is not None]
    if not v:
        return {"n": n, "cnt": 0}
    l500, l20 = v[-500:], v[-20:]
    return {
        "n": n, "cnt": len(v),
        "近500均": round(sum(l500) / len(l500), 6),
        "全程均": round(sum(v) / len(v), 6),
        "末20均": round(sum(l20) / len(l20), 6),
        "近500极值": (round(min(l500), 4), round(max(l500), 4)),
        "末20极值": (round(min(l20), 4), round(max(l20), 4)),
        "活跃": "%.2f/64" % (sub[-1]["active_ratio"] * 64),
        "末行": (sub[-1]["tick"], sub[-1]["at"], sub[-1]["hash"]),
    }

if __name__ == "__main__":
    rows = load()
    ns = [int(x) for x in sys.argv[1:]] or [129500, 133000, len(rows)]
    for n in ns:
        print(json.dumps(stats(rows, n), ensure_ascii=False))
