# life/ 迁移说明（MIGRATION）

本目录是从 Gitee `fyforyou/gitee-write-test` 迁入的 ling-life 实验运行体。2026-12-09 决定弃用 Gitee，代码股并入本仓，数据股归档云盘，本文记录每一件的去向与校验方式。

## 与 genshin 的关系

同一前提，两层分工：

- genshin（本 README）管输出层：模型输出拆成 `(X, Y)`，X 是 13 种可寻址动作，Y 是内容 —— 输出可回溯、可改。
- life/ 管状态层：运行体状态拆成 `state.json`（工作记忆）+ `log.jsonl`（过程记忆，逐 tick hash 链）—— 状态可复现、可校验。

两者都在回答同一个问题：这一步能不能定位、能不能重放、能不能验真。完整定位见 `docs/项目线三工程.md`。

## 迁入文件与校验

全部 9 个文件均经 git blob sha 双向比对（远端 = 本地，字节级一致），不是“看起来一样”：

| 文件 | 字节 | blob sha |
|---|---|---|
| `tick.py` | 14,687 | `81ebf49166e3259babe9022bb49a2a5a06bf3ee6` |
| `probe_gray.py` | 2,607 | `4f4e14a4c4fccebf149161f30014ef29b7f3f815` |
| `ops/recheck_metrics.py` | 1,680 | `ce5edf61093b6e3a7b55f5639f0054e0520ee556` |
| `ops/render_readme_v3.py` | 8,681 | `d72f6972cf4ef1b6193133bed872d6ebba850b13` |
| `exp_beta.py` | 5,601 | `98b6527ef1632005e9db5df2a1265c7540f1f955` |
| `exp_online.py` | 6,810 | `76089af16a2cc35dbc07c12d66950cad72af20cd` |
| `exp_phase.py` | 8,690 | `dccdfd701e8ccf8e3bfaed13714cfd4878386591` |
| `exp_nonperiodic.py` | 8,427 | `4ae3e77e8452bd9e669d5db8a1f8515298c8e72b` |
| `exp_transfer.py` | 8,459 | `91169e467994ab680291f855c2f73150df4116a7` |

## 数据与文档不放本仓

本仓是公开库，运行数据与自述文档放飞书云盘 `03_项目/04_ling-life`（folder token `GaE8fjkC0ltehfdpYMecGqWjnyg`）：

| 文件 | 字节 | 说明 |
|---|---|---|
| `说明_ling-life生命档案_20261209.md` | 18,628 | 运行体自述，由 `ops/render_readme_v3.py` 生成，截至 tick 186500 |
| `资料_ling-life状态_tick186500_20261209.json` | 22,802 | 当前工作记忆 |
| `报告_ling-life验证_20261108.md` | 7,048 | 首个持续存在体验证报告 |
| `资料_ling-life状态_tick5500_20261209.json` | 22,808 | 早期快照 |
| `资料_ling-life状态_tick7000_20261209.json` | 22,813 | 早期快照 |
| `资料_ling-life日志_尾5000行_tick186500_20261209.jsonl` | 1,008,690 | 2026-12-08T10:36 — 2026-12-09T04:30 的末 5000 行 |

## 未迁（有意）

- `log.jsonl` 全量：37,513,900 B / 186,500 行，只在原机器工作副本，未进任何远端。要归档得另行决定放哪。
- `push_gitee.py` / `push_round.py`：Gitee 推送脚本，已随弃用作废。
- `COLLAB_MEMORY.md`：协作记忆，权威源在云盘 `01_档案`，不进公开仓。

## 版本注意

- 本仓 `life/tick.py` 是 v0.4 合并版 14,687 B；原机器工作副本另有 2026-11-08 旧版 13,796 B，两者不可互换，勿互相覆盖。
- `exp_*.py` 需要 `numpy`，默认读同目录 `state.json` / `tick.py`；跑之前先确认 `state.meta.tick_count` 与日志行数对齐。
- `render_readme_v3.py` 必须在 `life/` 目录下跑（读 `log.jsonl` / `state.json`，写 `README.md` 与 `ops/round_stats.json`）。

## 上游

验证报告依据 `github.com/hctj353056/ling` 的神经元模型思路。
