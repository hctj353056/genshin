# -*- coding: utf-8 -*-
"""探灰区：p=0.02/0.03/0.05/0.07 各 3 seed，看「保留率降幅」落在哪、和「距理想」对不对得上。

为什么要这个探针：
  豆包 52098658 的判据 v3 是「降幅 >=10% 真非周期 / <5% 仅错相 / 5-10% 灰区」。
  但 v3 只在 p>=0.1 的档上验证过，5-10% 灰区没有一个实测样本落进去——等于空转规则。
  这个探针补 p=0.02/0.03/0.05/0.07，看 (a) 灰区能不能被命中 (b) 降幅和真实破坏（距理想）同不同向。

结论（已写进 exp_nonperiodic.py 判据 v4）：
  1. 10% 过高：p=0.05 s2 降幅 6.0%、p=0.07 s1 降幅 9.7%，两档查表已掉 1.9-2.2 点，
     是明确改了结构的档，10% 会把它们判成灰区/仅错相 → 门槛降到 5%，取消灰区。
  2. 降幅与破坏不同向：355 协议降幅 6.0% 的档距理想 -0.0457，降幅 7.7% 的档反而 -0.0402。
  3. 155 协议判据给反：p=0.07 s0 降幅 4.7%（判"仅错相"）但查表掉 2.0 点；
     p=0.02 s2 降幅 8.7%（判"真非周期"）只掉 0.7 点 → 155 不用保留率判定。
"""
import importlib.util as iu
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_nonperiodic as E  # noqa: E402

spec = iu.spec_from_file_location("tk", os.path.join(HERE, "tk_new.py"))
tk = iu.module_from_spec(spec); spec.loader.exec_module(tk)
tk.N_INPUT = 4
state = json.load(open(os.path.join(HERE, "st5500.json"), encoding="utf-8"))
orig = tk.env_input


def one(kw, TR, TE):
    fn, _ = E.make_env(**kw)
    tk.env_input = fn
    try:
        X, Y, h, c = E.run(tk, state, 0, TR + TE)
    finally:
        tk.env_input = orig
    ide, cut, cnt = E.ideal_and_cut(X, Y, TR, TR + TE)
    return cut, cnt, float(np.nanmean(c[TR:])), float(np.nanmean(h[TR:])), ide


def main():
    for TE, TR in ((355, 800), (155, 1000)):
        b = one(dict(mode="periodic"), TR, TE)
        print(f"## TE={TE} TR={TR}  baseline cut={b[0]} cnt={b[1]} "
              f"查表={b[2]:.4f} head={b[3]:.4f} 理想={b[4]:.4f}")
        print(f"{'p':>5}{'seed':>5}{'剔':>5}{'计入':>6}{'降幅':>9}{'查表':>9}{'head':>9}{'距理想查表':>11}")
        for p in (0.02, 0.03, 0.05, 0.07):
            for sd in (0, 1, 2):
                r = one(dict(mode="noise", p=p, seed=sd), TR, TE)
                drop = (1 - r[1] / b[1]) * 100
                print(f"{p:>5}{sd:>5}{r[0]:>5}{r[1]:>6}{drop:>8.1f}%"
                      f"{r[2]:>9.4f}{r[3]:>9.4f}{r[2]-r[4]:>+11.4f}")
        print()


if __name__ == "__main__":
    main()
