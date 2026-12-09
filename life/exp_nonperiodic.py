# -*- coding: utf-8 -*-
"""env 非周期改造实验（不碰 tick.py，全部 monkey-patch）

三档：
  periodic        原 env_input，基线
  drift-slow      phase = t*(1+0.001)  → t=1155 滑移 1.16 tick（< 最短周期 3）
  drift-fast      phase = t*(1+0.010)  → t=1155 滑移 11.55 tick（≈ 1 个最长周期 11）
  noise-p         每位以 p 概率替换为随机位；p=0.1/0.3/0.6，各 3 seed

判据 v4（v3 是豆包 52098658 提的「保留率降幅 10%/5% 双阈值」，我实测后调两处）：
  准入量 = 「计入样本保留率」相对同协议同 train 的 periodic 基线的降幅
    >=5%  → 该档确实改动了组结构，算真非周期测试
    <5%   → 仅错相（env 变了但组结构还在，这一档等于没测非周期）
  调 1：门槛 10% → 5%，并取消 5-10% 灰区。理由（probe_gray.py 实测）：p=0.05 s2 降幅 6.0%、
        p=0.07 s1 降幅 9.7%，两档查表已掉 1.9-2.2 点，是明确改动了结构的档；10% 会把它们判成
        灰区/仅错相。灰区在已测 20 档里有 0 个样本落进 5-10% 以外的可用区间，是空转规则。
        而 drift 两档最高降幅 1.6%，5% 仍留 3 倍余量。
  调 2：保留率只做「准入」，不做「效果」。效果一律看距理想——因为保留率与破坏程度不单调。
        355 协议：降幅 6.0% 的档距理想 -0.0457，降幅 7.7% 的档反而 -0.0402。
        155 协议更差：p=0.07 s0 降幅 4.7%（按 5% 判"仅错相"）但查表掉 2.0 点；
        p=0.02 s2 降幅 8.7%（判"真非周期"）只掉 0.7 点。判据在小样本下给反。
        → 155 协议不使用保留率判据，只做同向性检查。
  不用「剔除数增幅」：基线才 3 组时 +33% 没分辨力；同一百分比在 355/155 两协议也不等价。

主指标：
  在线一步预测，报「距该段理想」的差 + 该段理想（带剔除数）
  绝对值只做同档内 head vs 滚动查表；跨档只比「距理想」，155 只当同向性检查
"""
import argparse, copy, json, random
from collections import defaultdict
import numpy as np

PERIODS = [3, 5, 7, 11]
LC = 1155


def e_periodic(t):
    return [1 if (t % p) < (p // 2) else 0 for p in PERIODS]


def e_drift(t, eps):
    return e_periodic(int(round(t * (1.0 + eps))))


def e_noise(t, p, rng):
    base = e_periodic(t)
    return [(rng.randint(0, 1) if rng.random() < p else b) for b in base]


def make_env(mode, eps=0.0, p=0.0, seed=0):
    if mode == "periodic":
        return e_periodic, "periodic"
    if mode == "drift":
        return (lambda t: e_drift(t, eps)), f"drift eps={eps}"
    rng = random.Random(seed)
    return (lambda t: e_noise(t, p, rng)), f"noise p={p} seed={seed}"


def run(tk, state, from_tick, span):
    """在线一步：边学边评；同时记录 X / Y / head acc / 滚动查表 acc。"""
    s = copy.deepcopy(state)
    ob = tk.LR_BODY
    tk.LR_BODY = 0.0
    X, Y, hacc, cacc = [], [], [], []
    seen = defaultdict(list)
    try:
        for t in range(from_tick + 1, from_tick + 1 + span):
            r = tk.step(s, t)
            x = tuple(int(n["s"]) for n in s["neurons"])
            y = np.array(tk.env_input(t + 1), dtype=float)
            X.append(x); Y.append(y)
            m = seen[x]
            if m:
                mu = np.mean(m, axis=0)
                cacc.append(1.0 - float(np.sum((y - mu) ** 2)) / len(y))
            else:
                cacc.append(float("nan"))
            seen[x].append(y)
            hacc.append(r["pred_acc"])
    finally:
        tk.LR_BODY = ob
    return X, np.array(Y), np.array(hacc, dtype=float), np.array(cacc, dtype=float)


def ideal_and_cut(X, Y, lo, hi):
    """段内理想 + 剔除数 + 计入样本数；计入样本数是判据 v3 的分母来源。"""
    g = defaultdict(list)
    for i in range(lo, hi):
        g[X[i]].append(i)
    D = Y.shape[1]; se = 0.0; cnt = 0; cut = 0
    for _, idx in g.items():
        if len(idx) < 2:
            cut += 1; continue
        yy = Y[idx]
        se += float(np.sum((yy - yy.mean(axis=0)) ** 2)); cnt += len(idx)
    return (1.0 - se / (cnt * D) if cnt else float("nan")), cut, cnt


def env_shift(kw, span):
    """env 输入相对原 periodic 的逐 tick 改动率（只作描述，不作判据）。"""
    fn, _ = make_env(**kw)
    base = [e_periodic(t) for t in range(span)]
    alt = [fn(t) for t in range(span)]
    d = sum(1 for a, b in zip(base, alt) if a != b)
    return d / max(1, span)


def novelty(X, train_hi, lo, hi):
    """评估段里「状态未见」占比（只作描述：状态空间封闭在 88 个，训练已全覆盖）。"""
    seen = set(X[i] for i in range(train_hi))
    new = sum(1 for i in range(lo, hi) if X[i] not in seen)
    return new / max(1, hi - lo)


def verdict(drop, mode):
    """准入判据：只回答「这一档算不算真的非周期测试」，不回答「破坏多大」。"""
    if mode == "periodic":
        return "基线"
    if drop >= 0.05:
        return "真非周期"
    return "仅错相"


def sweep(tk, orig, state, cases, TR, TE, tag, use_verdict=True):
    span = TR + TE
    lo = TR
    print(f"## {tag}：train={TR} eval=tail{TE} span={span}（在线一步，边学边评）")
    rows = []
    for name, kw in cases:
        fn, _ = make_env(**kw)
        tk.env_input = fn
        try:
            X, Y, h, c = run(tk, state, 0, span)
        finally:
            tk.env_input = orig
        ide, cut, cnt = ideal_and_cut(X, Y, lo, span)
        rows.append(dict(name=name, kw=kw, sh=env_shift(kw, span),
                         nov=novelty(X, TR, lo, span), ide=ide, cut=cut, cnt=cnt,
                         hh=float(np.nanmean(h[lo:])), cc=float(np.nanmean(c[lo:]))))
    base = rows[0]["cnt"]
    print(f"{'档':<16}{'env改':>7}{'保留率':>8}{'降幅':>8}{'理想':>9}{'剔':>4}{'计入':>5}"
          f"{'查表':>8}{'head':>8}{'差':>8}  判定")
    for r in rows:
        keep = r["cnt"] / base if base else float("nan")
        drop = 1.0 - keep
        print(f"{r['name']:<16}{r['sh']*100:>6.1f}%{keep*100:>7.1f}%{drop*100:>7.1f}%"
              f"{r['ide']:>9.4f}{r['cut']:>4}{r['cnt']:>5}"
              f"{r['cc']:>8.4f}{r['hh']:>8.4f}{r['hh']-r['cc']:>+8.4f}  "
              f"{verdict(drop, r['kw']['mode']) if use_verdict else '不判·样本不足'}")
    if use_verdict:
        print(f"{'':16}基线计入 {base} 样本 | 准入阈值：降幅>=5% 算真非周期，<5% 仅错相（无灰区）")
    else:
        print(f"{'':16}基线计入 {base} 样本 | 本协议样本太少，保留率不给判定，只做同向性检查")
    for r in rows:
        print(f"    {r['name']:<16} 距理想：查表 {r['cc']-r['ide']:>+7.4f}   head {r['hh']-r['ide']:>+7.4f}"
              f"   （理想 {r['ide']:.4f}，剔除 {r['cut']} 组）")
    print()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="st5500.json")
    ap.add_argument("--tick", default="tk_new.py")
    ap.add_argument("--n-input", type=int, default=4)
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--eval-tail", type=int, default=355)
    a = ap.parse_args()

    import importlib.util as iu
    spec = iu.spec_from_file_location("tk", a.tick)
    tk = iu.module_from_spec(spec); spec.loader.exec_module(tk)
    tk.N_INPUT = a.n_input
    state = json.load(open(a.state, encoding="utf-8"))
    orig = tk.env_input

    cases = [("periodic", dict(mode="periodic")),
             ("drift-slow", dict(mode="drift", eps=0.001)),
             ("drift-fast", dict(mode="drift", eps=0.010))]
    for p in (0.1, 0.3, 0.6):
        for sd in (0, 1, 2):
            cases.append((f"noise p={p} s{sd}", dict(mode="noise", p=p, seed=sd)))

    print("# 判据 v4 = 计入样本保留率降幅，只做准入（vs 同协议同 train 的 periodic）；效果看距理想")
    print()
    sweep(tk, orig, state, cases, a.train, a.eval_tail, "主档")
    sweep(tk, orig, state, cases, 1000, 155, "敏感性 · 155 不给保留率判定", use_verdict=False)

    print("## drift 相位滑移核对（t=1155 处绝对滑移 = t*eps）")
    for eps in (0.001, 0.010):
        print(f"  eps={eps}: 滑移 {1155*eps:.2f} tick  |  相对最短周期3 = {1155*eps/3:.2f} 个  "
              f"| 相对最长周期11 = {1155*eps/11:.2f} 个")


if __name__ == "__main__":
    main()
