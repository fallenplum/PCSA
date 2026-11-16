# 2026-11-16仓库整理

本轮采用用户选定的保留提交身份方案，分支由72个整理为27个。45个移除名称对应的原提交均被保留分支完整包含。45个既有归档标签继续提供历史定位。

按分支头committer时间，2026年9月1日北京时间以前的命中数为0。实际移除依据为提交覆盖关系和关键实验入口。

## 当前文件树

| 分支 | 移出当前目录的文件数 | 移出文件逻辑字节 | 整理前目录字节 |
|---|---:|---:|---:|
| `codex/baseline-validity-repair-10lodo-v1` | 23 | 59,875,227 | 89,945,081 |
| `codex/dataset-metadata-baseline-closure-v1` | 25 | 80,211,356 | 236,138,079 |
| `codex/hcld-observation-dynamics-v1` | 273 | 323,298,851 | 994,530,562 |
| `codex/hcr-v1` | 284 | 362,843,690 | 469,608,140 |
| `codex/li-lodo-anchor-baselines` | 112 | 159,641,361 | 199,334,276 |
| `codex/m8-cross-architecture-audit` | 293 | 363,653,819 | 654,580,017 |
| `codex/mamba-official-factorial-10lodo-v1` | 273 | 323,298,851 | 1,274,630,726 |
| `codex/n44-literature-guided-mechanism-screen` | 293 | 363,656,258 | 788,272,582 |
| `codex/physical-cycle100-pm16-sr111-v1` | 273 | 323,298,851 | 1,231,761,038 |
| `codex/prefix-cycle-coordinate-audit-v1` | 273 | 323,298,851 | 1,231,624,153 |
| `codex/self-reference-selection-factorial-v1` | 273 | 323,298,851 | 1,231,473,668 |
| `codex/sr111-flow-anchor-query-v1` | 273 | 323,298,851 | 1,277,854,394 |
| `codex/sr111-vanilla-10seed-extension-v1` | 273 | 323,298,851 | 1,254,705,563 |
| `codex/sr-module-ablation-record100-v1` | 273 | 323,298,851 | 1,233,739,300 |
| `codex/srsr-fdg-optimizer-routing-gate-v1` | 25 | 80,211,356 | 254,815,843 |
| `codex/srsr-head-anchor-interaction-v1` | 25 | 80,211,356 | 243,264,643 |
| `codex/srsr-kernel-efficiency-evidence-v1` | 23 | 59,875,227 | 74,828,317 |
| `codex/srsr-physics-feature-state-dynamics-v1` | 25 | 80,211,356 | 301,387,582 |
| `codex/srsr-physics-v2` | 25 | 80,211,356 | 376,055,966 |
| `codex/srsr-representation-head-mechanism-v1` | 25 | 80,211,356 | 251,726,802 |
| `codex/srsr-viq-physics-design-v1` | 25 | 80,211,356 | 310,236,341 |
| `codex/top3-native-baselines-ablation-v1` | 273 | 323,298,851 | 1,260,910,369 |
| `codex/viq-physics-response-stages2-6-v1` | 25 | 80,211,356 | 421,839,715 |
| `codex/viq-q-coordinate-support-audit-v1` | 25 | 80,211,356 | 255,694,353 |
| `main` | 284 | 362,843,690 | 465,399,744 |
| `research/n36-mechanism-attribution` | 273 | 323,298,851 | 886,187,578 |
| `research/20261016-life-prefix-audit` | 320 | 363,796,883 | 855,810,021 |

表中同一历史blob可能出现在多个分支，逐分支字节数分别描述文件树，不能相加作为Git对象回收量。

主分支移出70份旧checkpoint、136份逐单元预测导出及78份控制台日志，合计362,843,690字节。源码、配置、原有聚合指标和正式报告沿用原blob。主分支README及仓库导航说明进行了整理。

## 修复前记录

旧补充实验的混合排名文件退出当前目录，经审计有效的NORM/FUSE共60条记录按原字段保留。有效性说明及原始执行锁继续提供复核依据。最终完整基线结果从关键文件索引进入。

旧预算的两份大型平均轨迹导出移入历史和离线镜像。旧预算聚合指标保留用于既有预算对照，最终轨迹导出继续保存在 `final_visualization/`。

## 体积和使用边界

整理前完整Git包为2,469,399,997字节。保留原提交身份意味着旧历史对象仍可访问，GitHub完整历史体积不会按当前目录删减量同步缩小。浅克隆可以只获取当前主分支所需快照。[GitHub说明](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) [Git克隆文档](https://git-scm.com/docs/git-clone)

完整镜像已通过 `git fsck --full`。整理验收核对保留引用的提交覆盖关系、原文件blob一致性和NORM/FUSE原字段复制。历史工件的恢复方法见 `RECOVERY_ZH.md`。研究训练继续处于暂停状态。
