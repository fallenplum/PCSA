# M3.0 — Zero-Training Origin and Trend Diagnostic

日期：2026-10-09。固定 seed 2024，B0/B1/B2，HUST、ISU_ILCC、RWTH、MATR 四个 source-only fold。

**结论：M3.0 已完成，M3.1 不运行。B2 起点误差劣化可以复现，但未获得支持起点抑制约束的机制证据。**

## 问题与边界

预测可以写成 `y = backbone + correction`。不同模型的最终误差差异同时包含主干和修正头的共同适应；修正头数值很大不自动等于不合理。为区分预测现象与机制，使用三条证据：固定模型的时距曲线、逐电池成对收益、同一 B2 检查点移除修正头的纯推理干预。

冻结协议在本轮前向推理前写入；已知 M2 的短期劣化用于提出假设，因此该规则属于分配实验预算的诊断规则，不属于完全独立的统计预注册，也不是显著性检验。没有训练、梯度、优化器、超参数搜索或检查点选择；原 M2 源代码和检查点保持不变。未访问 outer-test。

现有 M2 文件保存了 selected checkpoint 和 validation 逐电池汇总，没有完整的 B0/B1/B2 逐点预测。M3 从这些检查点做了 12 个纯前向重放单元，保存全部 128 个 query，可用既有线性插值重建 5000 点轨迹。

**没有可核验的 B0/B1/B2 source-train OOF 预测。** source-train 结果是模型训练所用电池上的 held-in 重放；source-validation 结果是历史检查点选择集上的 replay。两者都不是独立泛化验证，也不能当作交叉验证证据。零训练要求下没有新建交叉验证模型。

| 角色 | 电池出现次数/模型 | 唯一电池 | 起点和短期支持 | 长期支持 |
|---|---:|---:|---:|---:|
| source-train held-in | 1776 | 520 | 520 | 367 |
| source-validation replay | 191 | 56 | 56 | 37 |

窗口使用零基 canonical index：0–99 为观测；100 为第一预测点（物理 cycle 101，future offset 0）。起点 100:110；短期 100:150；中期 150:500；长期 500:5000。MAPE 的差异单位为百分点（pp）；有符号偏差和修正量单位为 SOH 百分点。

所有宏平均先在 fold 内等权 source-domain，再等权四 fold。逐电池结果先对同一电池的 fold 出现取均值，再每块物理电池一票。长期缺失不作为失败或零收益，单独报告支持数。

## 预测起点与短期误差

| 角色 | 模型 | 总体 MAPE | 起点 MAPE | 前 50 点 MAPE | 起点有符号偏差 (SOH pp) |
|---|---|---:|---:|---:|---:|
| source-train held-in | B0 | 1.389592 | 0.287186 | 0.393472 | +0.083125 |
| source-train held-in | B1 | 1.364022 | 0.260768 | 0.351586 | +0.098994 |
| source-train held-in | B2 | 1.350324 | 0.372125 | 0.412060 | +0.075705 |
| source-validation replay | B0 | 1.600693 | 0.295845 | 0.395059 | +0.030612 |
| source-validation replay | B1 | 1.595178 | 0.265422 | 0.340422 | +0.057648 |
| source-validation replay | B2 | 1.575374 | 0.437125 | 0.436258 | -0.026193 |

B2 相对 B1 的起点 MAPE 在两个角色、全部四 fold 都更差。这个现象的复现置信度为高（限定于这些固定模型和电池），但偏差符号不一致：例如 source-validation 的 HUST 为 +0.161351 SOH pp，ISU_ILCC 为 −0.305794 SOH pp。不能归纳成所有电池统一过估计或统一低估计。

![Origin error and correction](figures/M3_origin_diagnostic.png)

## 修正量随未来时距的变化

修正头本身存在明显的非零起点输出，但接下来变化缓慢。B2 的起点 domain-macro 修正在 held-in 四 fold 为 −1.069、−2.744、−1.291、−1.213 SOH pp；validation replay 为 −1.040、−2.738、−1.243、−1.163 SOH pp。第一 query 到第二 query（约 38.6 future offset）的修正变化绝对值中位数分别只有 0.00287 和 0.00292 SOH pp；头输出不是局限于起点的短促尖峰。

修正曲线使用全部 source 电池的所有 128 个 query，不用未来有效标签筛选支持，避免寿命较短电池退出后形成伪时距变化；误差曲线仍只在有效标签上计算，并提供每点支持数。不能把没有标签的晚期修正曲线解释为晚期预测准确率。

将 B2 修正头归零后，两个角色四 fold 的起点 MAPE 均增大：held-in 增大 1.050–2.342 pp；validation replay 增大 0.930–2.050 pp。起点改善电池比例（保留头相对归零头）为 515/520 和 55/56。冻结的“修正导致起点损伤、同时有长期收益”模式只出现在 4/367 和 1/37 块有长期支持的电池，远低于本轮 50% 预算分配门槛。

**这项干预表明，选定检查点的主干已与修正头共同适应，不能直接把该头当作可以安全抹除的后处理。** 它不能排除从头训练的约束架构可能有效，也不能证明当前 head 的分解具有唯一因果含义。更严谨的结论是：现有诊断没有证明“起点修正应该归零”。

## 同一电池的短长期收益冲突

收益定义为对照 MAPE − B2 MAPE，正数为 B2 改善。

| 角色 | 比较 | 有短长期标签的电池 | 短长期收益异号 | 短期损伤、长期改善 |
|---|---|---:|---:|---:|
| source-train held-in | B2_vs_B1 | 367 | 171 (46.6%) | 114 (31.1%) |
| source-train held-in | B2_vs_B0 | 367 | 218 (59.4%) | 95 (25.9%) |
| source-validation replay | B2_vs_B1 | 37 | 16 (43.2%) | 11 (29.7%) |
| source-validation replay | B2_vs_B0 | 37 | 20 (54.1%) | 10 (27.0%) |

![Battery conflicts](figures/M3_battery_conflicts.png)

散点图蓝色表示短长期收益同号，橙色表示异号；全部有效电池均显示，没有删除离群点。两轴使用标明的 symlog，保留零附近的线性部分。B2 相对 B1 的短期改善比例仅为 154/520（held-in）与 19/56（replay）；总体改善分别为 263/520 与 28/56。短期与长期冲突存在，但不是大多数电池统一表现为“短期损伤换长期收益”。异号统计有真实的长期支持要求，不能用全部电池数作为分母掩盖缺失。

## 不同 SOH 趋势电池的增益分布

趋势沿用 N13 的可观测 recent/medium/recent-minus-previous 描述符，不改变窗口。每 fold 的 recent-slope 三分位边界仅由 source-train 的 prefix 拟合并固定应用于 validation；唯一电池取 fold 分组的众数（同票按固定字典顺序），属于描述性分组，不用于模型选择。

| 角色 | 趋势组 | B2 vs B1 电池数 | 总体平均收益 (pp) | 总体收益中位数 (pp) | 总体改善比例 |
|---|---|---:|---:|---:|---:|
| source-train held-in | fast_decreasing | 179 | +0.001792 | +0.014098 | 53.1% |
| source-train held-in | intermediate | 171 | +0.104857 | +0.069407 | 64.9% |
| source-train held-in | slow_or_increasing | 170 | -0.156113 | -0.146649 | 33.5% |
| source-validation replay | fast_decreasing | 17 | +0.017137 | -0.014184 | 47.1% |
| source-validation replay | intermediate | 18 | -0.003608 | +0.019177 | 50.0% |
| source-validation replay | slow_or_increasing | 21 | +0.048321 | +0.050763 | 52.4% |

趋势分组的总体收益排序和正负号没有在两个角色上形成一致规律。held-in 的 intermediate 组改善、slow_or_increasing 组劣化，而 replay 的 intermediate 组接近零且略劣、slow_or_increasing 组平均改善。这种差异不能支持稳定的趋势条件门控规则；分组还可能同时反映 source-domain、退化噪声和有限样本差异。本报告保留逐 source-domain 诊断，未根据某一组的收益重选窗口或模型。

![Trend gain distributions](figures/M3_trend_gains.png)

趋势图箱体为 25–75% 分位数，中线为中位数，须为 1.5×IQR 范围；散点包括全部唯一电池（仅横向固定随机抖动）。纵轴 symlog，没有裁掉离群值。

## M3.1 的条件判断

冻结规则要求：两个角色中各至少 3/4 fold 同时出现 B2 比 B1 起点差、移除 B2 修正头改善起点、保留头改善长期，并且至少 50% 有短长期支持的唯一电池出现起点损伤/长期收益。实际匹配 fold 数为 0/4 和 0/4；对应电池比例 1.09% 和 2.70%。因此本轮判定为 `NO_GO`，`M31_NOT_RUN_DIAGNOSTIC_CRITERION_FAILED`。

这一判断针对本轮起点抑制假设；它不等于证明所有趋势修正机制无效。用户要求的稳定、具体且可解释的错误模式尚未得到机制闭环，因此未设计约束模块、未新增 loss，也未进行 M3.1 匹配训练。

## 验证、优势与风险

- 12 个 source-only 推理单元完成；共 5901 条模型/电池/fold 记录。原 M2 验证指标最大重放差异为 2.6e-06，低于预先使用的 1e-5 容差。
- NumPy 从 128 query 独立插值并重算所有窗口指标，最大数值差异为 9.23e-07；source IDs、split、模型和数据哈希、参数前后不变检查通过。
- 优势：零训练成本；保留负面结果；使用 held-in 复核和同检查点干预，避免仅由 validation 均值解释机制。
- 风险：单种子；两个角色均非真正 OOF；多个 fold 共享电池，不能视作独立样本；head-zero 是脱离共同训练状态的干预，不等同容量匹配重新训练；长期缺失存在生存支持偏差。
- 置信度：本轮数值事实与状态审计为高；错误机制归因为低；未开展的 M3.1 架构效果不作概率估计。

## 复现与结果文件

零训练重放：`python scripts/run_m3_zero_training.py --resume`（要求既有官方 Mamba2 CUDA 环境、canonical corpus 和 M1/M2 selected checkpoint）。

原始预测与完整标签探针保留在本地 ignored `prediction_queries.npz`，用于 source-only 数值审计；Git 中另存只含模型输出/ID/query position 的 `prediction_exports/*_queries.npz`。结果导出不包含 SOH prefix、趋势输入、未来 target 或权重。模型输出可重建全轨迹；重新核验误差仍需要本地 canonical corpus。

`run_manifest.source_commit` 沿用 parent M2 commit 字段；本次 M3 执行身份由 `source_sha256` 的四个冻结源文件哈希给出。后处理报告/绘图使用单独 release 哈希，不回写推理 manifest。

- `results/m3_zero_training/overall_summary.csv`：等 fold/domain 总体指标。
- `horizon_error_curve_summary.csv`、`correction_query_curve.csv`：有标签误差与恒定电池支持的修正时距曲线。
- `unique_battery_gains.csv`、`short_long_conflicts.csv`：逐电池收益、冲突和明确支持数。
- `trend_groups_with_support.csv`、`source_domain_diagnostics.csv`：固定趋势组与 source-domain 风险。
- `audit/M3_ZERO_TRAINING_AUDIT.json`、`results/m3_zero_training/M3_DECISION.json`：源边界、数值复核和 M3.1 条件判定。

## 拓展思考

未来若重新开启这条方向，应先取得未参与拟合和检查点选择的 source-train OOF 预测，再核验起点错误是否由特定可观测状态稳定预测。当前数据不足以直接制定趋势门控或归零约束。

## 你可能想知道

总体 MAPE 改善与多数电池、所有时距改善是三个不同命题。M3 显示 B2 的短期改善比例低于总体比例，且缺少统一偏差方向；报告保留了这些差异，没有用少数大收益替代逐电池一致性。
