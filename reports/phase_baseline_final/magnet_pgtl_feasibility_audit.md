# Stage 2B 可行性体检与协议审计报告：`MAGNet` 与 `PGTL-LSTM`

> **审计原则**：先审后训，严格杜绝为强行凑数而魔改模型结构、破坏核心域泛化/迁移机制或引入未来 EOL / 测试域泄露。

---

## 1. `Ruifeng-Tan/MAGNet` 官方代码审计结论：`MAGNET_PROTOCOL_GAP`（跳过训练）

- **官方仓库**：`https://github.com/Ruifeng-Tan/MAGNet`（对应论文：Tan et al., *Forecasting battery degradation trajectory under domain shift with domain generalization*, Energy Storage Materials, 2024, 103725）
- **核查核心源码**：`README.md`、`finetune.py`、`data_provider/data_loader.py`、`exp/exp_main.py`

### 硬性协议冲突（4 项结构性不兼容）

1. **任务范式根本冲突（全生命周期滑动窗口短预测 vs 早期全寿命单次预测）**：
   - `MAGNet` 的核心数据管线 `Dataset_Battery_cycle_ShortLongMove`（`data_loader.py:L63–180`）与评估管线 `predict_specific_cell_new`（`exp_main.py:L1128–1200`）执行的是**滑动窗口移动视距预测**：在 NCA/NCM 上采用 `seq_len=10, pred_len=150`，在 LFP/NE 上采用 `seq_len=20, pred_len=500`，并在目标电芯的**整个生命周期**上不断滑动输入真实历史窗口 `(Qd, Ed)[t-sl : t]` 来拼接全寿命曲线。
   - 这与本工作“仅观测前 `S ∈ {10, 25, 50, 100}` 圈，零后续反馈单次外推未来 `5000` 圈”的早期全寿命预测任务存在本质冲突。若强行改为单次 `S → 5000` 预测，将彻底摧毁其滑动窗口机制与 `Informer (d_model=8~12)` 解码器结构，沦为失真魔改版。
2. **输入模态不兼容（仅 2 维循环级标量 vs 原始充放电波形）**：
   - `MAGNet` 仅接收 2 通道循环级标量序列（`enc_in=2`：放电容量 `Qd` 与放电能量 `Ed`，`d_model=8~12`），不具备处理充放电电压/电流/容量原始波形的能力。
3. **单化学体系定标与真实剩余寿命（TDDG）标签依赖**：
   - `MAGNet` 按单一化学体系分别训练（NCA 固定 `nominal_capacity=3.5 Ah`，LFP 固定 `1.1 Ah`，`finetune.py:L118–121`），并依赖硬编码工况文件名前缀划分元学习域。
   - 其核心辅助损失 **TDDG Loss**（`exp_main.py:L370–386, L456–472`）监督每条样本到真实 EOL 的剩余循环距离 `cycle_distance = max_cycle - current_cycle`。在 `BatteryLife V10` 的 `Train_578` 中，有 **101 颗右删失电芯**没有真实 EOL，且跨越 10 个异构数据集与 `0.74–74 Ah` 多规格电芯，无法在不破坏其核心 TDDG/元学习损失的前提下直接接入。
4. **原作者基准交叉印证**：
   - 同一作者（Ruifeng Tan）在其后续统一早期全寿命预测基准 **`BatteryMFormer`（BatteryLife V10/V11, `S=1..100 → 5000`）** 中同样未将 `MAGNet` 纳入该协议的基线对比，进一步印证两者属于不同任务范式。

**裁决**：记录为 **`MAGNET_PROTOCOL_GAP`**，严格按门禁要求跳过训练，严禁魔改假版本。

---

## 2. `PGTL-LSTM` 可复现性与协议冲突书面评估（不手写替代版）

- **公开源码检索状态**：经检索 GitHub 及学术索引，**未发现 `PGTL-LSTM`（Physics-Guided Transfer Learning LSTM）公开官方代码仓库**（相关文献多未开源或仅保留实验室内部脚本）。
- **核心协议冲突分析**：
  1. **目标域/目标电芯微调冲突（Transfer Learning / Fine-Tuning）**：物理引导迁移学习 LSTM 路线的核心增益依赖于在目标域或目标电芯的早期标注循环上冻结底层特征、微调顶层 LSTM/全连接权重；而本工作的严格跨老化工况协议（`Train_578 → VAL_183`）禁止在 `VAL_183` 上进行任何梯度更新或目标电芯微调。
  2. **按真实寿命比例切片导致的未来 EOL 泄露风险**：部分迁移学习退化文献按真实寿命百分比（如前 20%–30% EOL）截断输入序列，在推理阶段隐式依赖未知的真实 EOL，与本工作严格固定循环前缀 `S ∈ {10, 25, 50, 100}` 的因果约束冲突。
- **本工作已有公平代表**：主表中已包含严格零微调、严格遵守 `S ∈ {10, 25, 50, 100}` 因果协议的 **`PG-LSTM`（`Implemented Baseline`, 295,554 参数，施加单调性与平滑性物理轨迹约束）**，已充分代表“物理曲线约束 LSTM”路线（`Cell Change MSE = 0.0007385`，为全部外部基线中表现最强者）。

**裁决**：仅出具书面可复现性评估报告，本轮不强行手写 `PGTL-LSTM` 替代版。
