# N40 预注册：Prefix-Conditioned Adaptive Trajectory Refinement

父提交：`28aa19822b3979e244eb6243edcd6ac1f21d13c8`。只改 Decoder，保留 RAW+SOH、K=100、GlobalConv、四层历史 Transformer、原始 SOH100 Anchor 与 128 点粗预测头。

## 首轮六个 cells

| Cell | 修正结构 | Decoder 参数 |
|---|---|---:|
| E0 | 原始 SADT，无新增修正 | 65,920 |
| E1 | 精确 N39 D1R，联合隐式修正 | 225,569 |
| E2 | 精确 N39 D3R，全轨迹 MLP 修正 | 225,395 |
| E3 | 两个 N39 修正分支，全局静态门控与门控条件特征调制 | 385,724 |
| E4 | 同样两个分支，prefix+未来坐标动态门控与门控条件特征调制 | 386,804 |
| E5 | 256→384→433→128 单分支修正 | 386,865 |

E3/E4 的 Decoder 参数差 0.28%，E4/E5 差 0.016%。没有无效的参数填充。原模型保留的兼容性参数在 active/total 统计中区分。所有修正读出层零初始化，六个模型初始化时 eval 预测逐位相同。

## 固定训练

四任务：HUST→ISU_ILCC、ISU_ILCC→MATR、RWTH→Stanford_2、MATR→Tongji。其中箭头左边是禁止用于训练/筛选的 outer 域，右边是 source-internal holdout。seed=2024，总计 24 fits。

沿用 AdamW、LR 3e-4、weight decay 1e-4、batch32、40 epochs 上限、patience10、clip1、原 masked query MSE、相同 DataLoader 顺序。每次只按 source-validation 的 decoded full-future dataset macro MAPE 选模型；选中后才评价 inner 一次。

MAPE 直接复用原 metric_rows，保留 decoded real SOH >0.01 有效性规则；辅助长 horizon 也调用同一函数。不得依据本轮结果更改有效点或域集合。

## 晋级条件

预先锁定：E4 相比 E0 的四域平均改善至少 0.05 pp，至少 3/4 域正向，最差域改善不低于 −0.25 pp；相比 E1、E2、E3、E5 **各个**强对照，平均改善至少 0.03 pp 且至少 3/4 域正向。所有条件同时满足才扩大至 42/2024/3407 三种子以及预留的 HUST、CALCE source-internal tasks。

允许首轮 24 fits 全部完成后做至多一轮针对性结构改进，必须在新 fits 前锁定设计及匹配静态/单分支对照。不得修改预测损失、输入、任务或筛选指标。失败结果完整保留。

## 路由和解释边界

路由输入仅是 pooled prefix latent `[B,128]` 和固定坐标特征 `[128,3]`。dataset ID 仅用于事后指标汇总，不传入模型；未来 SOH、EOL、target mask 均不传入路由。

E4 的 gate 在未来点注意力之前以及 MLP GELU 之前调制通道特征，随后也权重修正输出。E3 保持相同调制结构，只将 gate 改成两项全局参数。两分支都实际运行，本实验没有稀疏计算或推理加速宣称。

保存 selected checkpoint 在整个 source-validation 上的 gate 轨迹、跨电池变化、h=50/100/200/500/1000、entropy、horizon correlation 及两分支实际修正量。gate 变化只证明模型使用了动态函数，是否有预测收益由 E4 对强控制的 MAPE 比较决定。
