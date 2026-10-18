# N36 匹配归因：原实现与训练合同审计

审计日期：2026-10-18。固定基线：`4693f62003df1e5febeaa036e16e584580de3ae0`。本文件记录对实际代码的静态核查，不代表新模型工程验收、训练或独立复算已完成。所读源码的 SHA256 和定位见同目录 `ORIGINAL_IMPLEMENTATION_AUDIT.json`。

**执行结论：上游前缀因果性门槛未通过，R0/R1/R2/R3 全部停止在训练前。正式训练启动/完成/失败均为 0，32 个正式单元未启动；调试训练 0，优化器更新 0。** 具体 physical 血缘和停止依据见 `PHYSICAL_AND_LINEAGE_AUDIT.md`。本审计没有打开真实数据数组、运行模型、读取逐电池指标或评估 outer。

## 1. 实际训练合同

直接依据 `scripts/run_n36_batch.py`，而不是从历史报告或更早配置的描述推断。

| 项目 | 固定代码的行为 | 定位 |
|---|---|---|
| 优化器 | `AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)`；所有传入参数使用同一组，未声明特殊 norm/bias 衰减分组 | 56–57 行 |
| batch / 顺序 | batch 32；仅 train shuffle；num_workers=0；CUDA 时 pin_memory=True；train 使用 `Generator().manual_seed(seed)` | 54–55 行 |
| 训练预算 | epoch 1–40；连续 10 个 epoch 没有严格改善即停止；没有强制最小训练轮数 | 81–83、109–110 行 |
| 梯度与精度 | 梯度范数上限 1；CUDA 下 float16 autocast 和 GradScaler；CPU 不启用二者 | 59、87、93、103 行 |
| 损失 | 取 128 个固定 query 处的 target/mask；float32 平方误差乘 mask，除以该 batch 有效 query 元素总数，分母 clamp_min(1) | 65、89–91 行 |
| A1/A2 正则 | `fit(..., reg='NONE')`；`NONE` 返回标量零，不添加时段均衡项或重建项 | 23–24、37 行 |
| source-validation 选模 | 每个 epoch 在 val 上计算等域全轨迹 MAPE；仅 `value < best` 更换权重，平局保留较早权重 | 105–110 行 |
| 评估支持 | 完整轨迹线性插值到 5000 槽；屏蔽前 100 槽，再按 target mask 和真实 SOH>0.01 评分 | 7–17 行；`run_n32_local_cycle_attribution.py` 124–138 行 |
| 恢复机制 | 保存模型、optimizer、AMP scaler、最佳状态、epoch、各 RNG 和 loader RNG；恢复这些对象的代码存在 | 69–78、111–115 行 |
| 独立复算 | 当前仅静态确认保存/恢复路径；新实验没有 checkpoint，未完成 replay 数值一致性验收 | 未执行 |

因此，用户指定的 lr、batch、40 epoch 和 patience 10 与本次实际源码一致；未发现需要改用 300 epoch 的依据。旧 `configs/N1_CANDIDATE_CONFIG.json` 顶层叙述仍写“禁止 anchor/绝对预测”，但 N36 覆盖 forward 后实际加 anchor，不能把那段旧描述当成 N36 的执行语义。实际历史主干为 d_model=128、4 个 history block、8 heads、hidden=256、dropout=0.1；`run_n7_pretraining_audit.py:94–105` 从该 JSON 构造 N1-C0_DIRECT。该旧配置描述不一致已记录，未据此修改 N36。

## 2. A1 与 A2 不是单一输入消融

`src/models/n36_change_context/model.py:21–32,39–47,69–80` 明确显示：

- A1 保留原 `base.cycle_encoder`。forward 内复制 curves 并将前三个 V/I/Q 通道清零，第四个坐标通道保留；共同 physical 仍输入该 cycle encoder。原编码器为两层 Conv1d（4→32，k9/s4/p4；32→64，k7/s4/p3）、GELU、池化至 8 点，拼接 3 维 physical 后投影至 128，并使用 LayerNorm/GELU（`src/models/n1_history_query/model.py:44–64`）。
- A2 将原 cycle encoder 替换为 Identity，新建 `soh_projection: Linear(3,128)`、两个完整 `LocalEncoder('tcn', width=32, hidden=96)` 和 `fusion: Linear(256,128)`。每个 LocalEncoder 含 15 个长度 20 的 patch、3×20→32 投影、LayerNorm、可学习 patch 位置、跨记录 depthwise/pointwise TCN 和 readout（`src/models/n35_dual_axis/encoders.py:7–41,44–72`）。
- A2 仅将 context **输入**置零，保留整个 context_encoder。bias、位置参数、norm 和 readout 可产生可学习常数及 mask 相关响应。零输入不等于没有支路或没有支路参数；这是结构推论，尚不是本轮梯度实测。
- 两者都在 history 前加入共同位置参数，经相同 history blocks/norm、带 mask 平均池化和 direct_head，再加本电池 anchor（`model.py:82–89`）。

历史 A1→A2 的收益同时改变了编码器参数化和数值输入；不能直接解释为差分信息独立有效，更不能解释为电化学因果。用户本轮 R0=A1、R1/2/3=同一完整 A2 结构的设计针对了这个混杂，但四臂尚未实现、初始化核验或训练。

## 3. 标准化、参考与 anchor

1. `scripts/n36_common.py:59–61` 先用该任务 source-train 的索引调用 `n1.fit_stats`，再构造 Dataset。`scripts/run_n1_candidate_screen.py:63–78` 对 source-train RAW 的电池/记录/曲线点轴计算逐通道均值方差；physical 的统计也仅取 source-train，标准差小于 1e-6 时置为 1。**原统计代码未按缺失 mask 筛除填充值。** 本轮没有重估或修改统计。
2. `scripts/run_n1a_input_attribution.py:95–107` 先标准化 RAW；physical 由 `soh_input` 和两个 cycle_features 拼接并标准化。N1A-V4 保留 SOH physical[0]，将 physical[1:] 清零。N36 Dataset 对标准化后 curves 计算 reference/delta（`n36_common.py:34–41`）。
3. `src/models/n36_change_context/encoders.py:5–17` 使用固定最早 5 个槽位，先以 cycle mask 将缺失槽替换为 NaN，再按记录轴计算 25/75 分位并截尾求 nanmean；reference 非有限则报 `BLOCKED_NO_VALID_EARLY_REFERENCE`。差分为 `(standardized_RAW-reference)*valid`，没有第二套 delta z-score。
4. `scripts/run_n32_local_cycle_attribution.py:114–121` 要求 cycle_mask[99] 有效；anchor 为本电池 `soh_prefix[99]`，没有 physical z-score。`model.py:89` 直接调用 direct_head 并只加一次 anchor；没有调用旧 base.forward 再次加锚点。
5. 输出与标签的真实 SOH 单位换算为 `0.8+0.2*encoded`。MAE/RMSE 在该真实 SOH 数值单位上计算。全轨迹 MAPE 先逐电池平均有效点，再域内平均，最后等域平均；不是把全部时间点混成一个加权总体（`run_n32_local_cycle_attribution.py:124–138,160–171`）。N36 覆盖 τ 指标位置为 `99+τ`，τ∈{50,100,200,400}，是记录偏移，不能据变量名推定真实物理循环间距（`n36_common.py:82–90`）。

## 4. 初始化和顺序：代码路径已知，匹配验收未执行

`scripts/n36_common.py:73–80` 先 `seed(s)` 构造共同 base，记录 base state hash 和 position/history_blocks/history_norm/direct_head hash；保存 CPU/CUDA RNG 后以 `s+3600` 构造 N36 专属结构，再恢复原 RNG。`scripts/n35_common.py:35–38` 同时设置 Python/NumPy/Torch 种子及 cuDNN deterministic=True、benchmark=False。训练 shuffle 使用独立 seed=s 的 Generator。

这一构造路径可为 R0 与 A2 家族提供共同 history/head 初值，并可让使用同一构造器的 R1/2/3 获得同结构初值。**当前没有 R1/2/3 的结构或 tensor hash，不能将“可做到”写成“已通过”。** 仍需对未来实际构造对象逐 tensor 验证，并记录完整结构/初始化哈希。共同 base 还实例化了 direct forward 不使用的 query/semantic 头；总参数数、优化器参数数与实际有梯度参数数必须区分，不能宣称每个已声明参数均有梯度。

## 5. 原 runner 不能直接执行本轮合同

`scripts/run_n36_batch.py:118–123` 在每个 fit 结束、保存该单元选中权重后，立即评估该单元 inner；`n36_common.py:59–60` 也同时构造 train/val/inner。该流程**不满足本轮“先完成全部 32 个 source 训练和 checkpoint 选择，再统一 inner 评估”的屏障**。未来若具备执行资格，必须新建相应调度/阶段分离并验收，不能直接启动旧 runner 或让其继续 P3。当前没有实施此改动，也未启动旧 runner。

## 6. 尚未通过的工程验收与解释边界

| 验收项 | 当前证据/状态 |
|---|---|
| 四臂同一输入/target/评分支持；R1/2/3 同结构同初值 | 尚未实现、未验收 |
| R1 两槽严格为零；R2/R3 实际张量符合定义 | 尚未实现、未验收 |
| 修改上游第 100 条后数据不影响前缀/统计 | 共享 SOH 上游存在可达反例；未通过；见血缘审计 |
| anchor 只加一次且来自本电池有效第 100 槽 | 静态代码路径确认；当前数据血缘因果性未确认 |
| 缺失、NaN、全缺失处理 | 原标准化输出不统一按 mask 重新清零；delta 的 NaN×0 不能消除原始 NaN；历史缓存实际是否含该情况未检查。全缺失历史由第 100 槽有效检查拒绝，最早五槽无有效参考也拒绝。不能写成通用缺失健壮性已验收 |
| 有效损失分母 | 分母是有效 query 元素数且 clamp_min(1)；若 masked target 自身 NaN，NaN×0 仍会触发非有限损失。仅确认公式，不证明真实缓存所有 masked 值有限 |
| RAW 非零输入影响输出、各声明模块梯度路径 | 未执行；静态可达不代替数值扰动和梯度测试 |
| checkpoint 恢复与独立复算一致 | 原保存/恢复代码存在；本轮未执行 |
| 新增错配诊断匹配变量、尺度及支持规则 | 因训练前停止，未建立实际诊断队列或查看新预测 |

优势：本审计将真实训练合同、编码器混杂和源端/inner 调度边界拆开记录，保留原 L 合同不变，避免用改标签或换清洗流程掩盖风险。局限：静态代码不能给出历史缓存中真实受影响电池的比例，也不能替代四臂匹配实验。本轮没有新的 R1−R0、R3−R1、R3−R2 或 R2−R1 统计；不能补写新收益、独立机制结论或高级网络有效性。

置信度：实际代码结构、优化器和运行顺序为高；真实历史缓存上游污染发生率未判定；四臂匹配收益没有证据。恢复执行的必要条件是针对原冻结 L 数据补齐可验证的前缀来源和统计依赖，或明确记录该合同无法满足本轮可观测性要求；本轮不擅自重建 L、不切换 HCLD C。
