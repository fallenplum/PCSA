# N30 — Outer State-Anchor Confirmation

## 结论

N30 在锁定的 10-fold × 3-seed lithium outer LODO 上完成 **60/60 fits**，独立审计为 **PASS**。两 cell 都是 807,652 参数的 exact H0：RAW V/I/Q + SOH → GlobalConv → 4-layer pre-norm Transformer → masked mean → 128-query direct head；唯一改变是输出坐标。

| Cell | 坐标 | Equal-dataset outer MAPE |
|---|---|---:|
| ABS_DIRECT | `y_hat = D(H,q)` | 3.529104% |
| **ANCHOR_DIRECT (SADT)** | `y_hat = SOH100 + D(H,q)` | **2.763750%** |

以 ABS_DIRECT 减去 ANCHOR_DIRECT 定义增益：**0.765353 pp**；10 个目标域中 **9/10** 个为正，按目标域 bootstrap 95% CI 为 **[0.334245, 1.220121] pp**。三种子等域宏平均增益分别为：42 = 0.772377 pp，2024 = 0.755458 pp，3407 = 0.768226 pp。

因此 N30 的预注册门槛通过，state-anchored direct coordinate 进入最终候选。该结果支持 **SADT（State-Anchored Direct Trajectory）** 的坐标机制；它不证明任何未测试的 knee、consistency、domain-alignment 或额外 decoder 模块有效。

## 逐域增益（ABS − ANCHOR，pp）

| CALCE | HUST | ISU_ILCC | MATR | MICH | RWTH | SNL | Stanford_2 | Tongji | UL_PUR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.328111 | 2.291808 | 0.956313 | 0.864889 | 0.851403 | 0.282717 | -0.627585 | 1.147335 | 0.538516 | 1.020028 |

SNL 是唯一负向域（−0.627585 pp）；其余九域均改善。该异质性仍需保留在论文中，不能写成每个域都受益。

## 严格匹配与审计边界

- 60 个 run 均为 COMPLETE；target-fold test 只在 source-validation 选择完成后访问一次。
- 30 个 ABS/ANCHOR 配对的 initial model state hash 全部一致。
- 每一对在两 cell 实际运行 epoch 的共同前缀上，DataLoader source-order hash 全部一致；early stopping epoch 可以不同，这是预注册 patience 选择的自然结果。
- 参数量、数据、optimizer、batch size、40 epoch 上限、patience、梯度裁剪和 metric 完全相同。
- 不保留 `.pt/.pth/.ckpt` 或 dense prediction array；只保留 manifest、hash、训练历史和逐电池 metric rows。
- `N13_OUTER_LODO` 的 H0_DIRECT anchor 结果为 2.763750%，与本轮 ANCHOR_DIRECT 完全一致，作为复现交叉检查。

## 最终候选架构

SADT 由四部分组成：

1. **Raw electrochemical cycle encoder**：GlobalConv 将每个 cycle 的 V/I/Q 曲线压成 cycle token，并保留 SOH prefix 输入。
2. **History backbone**：4-layer pre-norm Transformer 建模跨 cycle degradation context。
3. **Masked-mean history state**：对有效 cycle token 做 masked mean，得到全局历史状态 `H`。
4. **State-anchored direct trajectory head**：128 个固定 horizon queries 输出 residual `D(H,q)`，再用同一电池 cycle-100 的 SOH 作确定性重构：`SOH_hat = SOH100 + D(H,q)`。

该设计解决的是 absolute future SOH 的 dataset/battery health offset；不是通过增加参数或更换 decoder 得到的增益。TH1 development cross-backbone panel 还显示 anchor 在 MLP、GRU、Transformer、CPTransformer-FM、BatteryMFormer、ConvTimeNet、DLinear 七类 backbone 上均为正，但这些 family-level 结果属于 development evidence；本 N30 才是 H0 anchor 的 untouched outer confirmation。

## 优势、风险与置信度

**优势**：坐标变化被严格隔离；外层目标域未参与训练或选择；三种子、十个目标域、paired hash、single-access test 和 bootstrap 均通过；平均增益 0.765353 pp，且 9/10 域正向。

**风险**：anchor 使用 cycle-100 SOH，任务仍固定 K=100；N30 不能证明 anytime/multi-stage 泛化；SNL 的负向结果说明机制不是无条件收益；与 legacy baseline 汇总表若协议/数据处理不同，不能直接做跨协议排名；参数和 backbone 固定为 H0，不能外推到未测试的其他模型族。

**置信度评级**：N30 artifact、配对协议和外层增益为**高**；SADT 在当前十个 lithium domains 上的平均改善为**高**；相对不同数据协议的六 baseline 排名及 K≠100 的泛化为**中/低**，需要同协议重跑后才能宣称。

## 复核入口

```powershell
D:/Anaconda/envs/tslib/python.exe scripts/audit_n30_outer_anchor_confirmation.py
D:/Anaconda/envs/tslib/python.exe scripts/finalize_n30_outer_anchor_confirmation.py
```
