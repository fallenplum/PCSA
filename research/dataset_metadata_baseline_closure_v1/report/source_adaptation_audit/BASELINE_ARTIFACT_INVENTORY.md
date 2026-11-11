当前文件记录初次工件定位时的状态。随后恢复的工件及数组复算以本目录的公开进度和visualization认证为准，原文中的待恢复状态保留其历史含义。

# 既有10LODO基线工件与候选清单

## 统计边界

所有三种子行使用31415、2024、1234，576块电池及前100条provided-record VIQ和point mask。原三种子根据既有SR目标域结果事后选择，这些比较有历史研发曝光。下面的风险仅描述既有结果，用于整理候选，不参与新训练超参数设定。本次没有打开目标逐电池数组，也没有重新认证其数值。

| 模型 | 历史域等权MAPE | 种子数 | 单元数 | 描述性五候选 |
|---|---:|---:|---:|---|
| Mamba3-Flow | 6.267302% | 3 | 30 | 是 |
| Vanilla-Mamba2-Flow | 6.298681% | 3 | 30 | 是 |
| BatteryMFormer-VIQ | 8.013119% | 3 | 30 | 是 |
| IC2ML-VIQ | 8.252689% | 3 | 30 | 是 |
| iTransformer-VIQ | 8.288278% | 3 | 30 | 是 |
| MambaSL-VIQ | 10.202400% | 3 | 30 |  |
| CPMLP-VIQ | 10.830461% | 3 | 30 |  |
| S-Mamba-VIQ | 12.440872% | 3 | 30 |  |
| CPTransformer-VIQ | 16.266863% | 2 | 20 |  |
| RUL-Mamba-VIQ | 25.151802% | 3 | 30 |  |
| PatchTST-VIQ | 36.398274% | 3 | 30 |  |
| TimeMixerPP-VIQ | 43.657142% | 3 | 30 |  |

SR-111同三种子历史风险为5.547768%。SambaMixer原FP32目标评价29/30完成，完整三种子十域排名仍缺一个单元。CPTransformer已有2024/3407两种子，无法直接替代当前三种子对照。

## 实际工件位置与可复用边界

- Mamba3-Flow和MambaSL-VIQ的正式source receipts位于 `[PRIVATE_PATH_REDACTED]`，私有transport目录各有30份完整source tar。对应聚合位于同根 `results/viq_only_10lodo_official_mamba_factorial_comparison_v1/FINAL_SUMMARY.json`。

- BatteryMFormer-VIQ和IC2ML-VIQ的31415/1234源工件位于 `[PRIVATE_PATH_REDACTED]`，2024工件位于 `.cache/viq_only_10lodo_v1/fits/`。两模型各30份source fit receipt、selected checkpoint和history均实际存在。各文件路径和SHA记录在BASELINE_ARTIFACT_REGISTRY.json。

- iTransformer本轮二十份新训练工件位于 `[PRIVATE_PATH_REDACTED]`，2024十份复用路径由 `_baseline_validity_repair_v1/private/RECOVERED_2024_ARTIFACT_PATHS.json` 绑定。当前公开评分来自完整模型子矩阵，不将整个七模型阶段称为210目标评价全部成功。

- Vanilla-Mamba2-Flow三种子聚合及逐unit风险位于 `[PRIVATE_PATH_REDACTED]`。本次发现其新增种子的canonical `.cache/viq_only_10lodo_flow_seed_extension_v1/fits/` 和 `evaluations/` 目录已不存在。聚合认证继续保留，新增种子的checkpoint或完整source归档仍需按实际归档binding定位。当前清单不将仅有聚合解释为权重已找到。

Vanilla后续工件定位已找到真实的 `results/viq_only_10lodo_flow_seed_extension_v1/PER_SEED_EXPORT_AUTHENTICATION.json`，SHA为 `641f323a6dee141fa26916a1810db5cae8c43d98e894178a1982b86d92131166`。原认证覆盖200份独立复算数组，并逐单元绑定评价回执、target数组、selected和source seal的SHA。本次对所需30份Vanilla中的2024种子10份target数组与10份评价回执做文件字节SHA核验，全部一致，未解压数组成员。新增两个种子的20份target仍待恢复。私有恢复清单位于 `_dataset_metadata_baseline_closure_v1/private/VANILLA_THREE_SEED_RECOVERY_PLAN.json`，服务器origin路径来自既有真实效率回执，本次未由子任务SSH实时核实。

- CPTransformer的旧两种子聚合位于同根 `results/viq_only_10lodo_v1/FINAL_SUMMARY.json`，历史域等权MAPE为16.266863%。若后续纳入31415/2024/1234三种子主表，需先补充缺失种子或另列两种子表。

## 资格说明

五候选是Mamba3-Flow、Vanilla-Mamba2-Flow、BatteryMFormer-VIQ、IC2ML-VIQ和iTransformer-VIQ。原生辅助目标、主损失、预算和Flow任务适配存在已登记差异，因此同部署输入和同评价不代表训练算法相同。需要沿用各自的任务适配名称与源认证。

本清单的优势是直接定位完整source工件并保留缺失位置，风险是仍需最终数组loader对每份评价receipt、预测数组、合法mask和scaler做SHA及独立复算。SOURCE_HISTORY_SUMMARY.json已独立核对全部210份source history SHA，target数组重算由父任务的可视化/统一评分入口完成。
