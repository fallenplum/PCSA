# 03｜PCSA 算法与实现

## 1. 输入与输出

对一节电池的可见前缀 `t=1..K`：

- `z_t`：Moirai-MoE 经 battery LoRA 后提取的逐循环表征；训练 PCSA head 时冻结。
- `x_t=[SOH_t, CE_t, EE_t]`：仅用当前 fold 的 train statistics 标准化。
- `m_t`：有效循环 mask。
- 输出：长度固定为 5000 的预测张量，评价时只取该电池 `K+1..EOL` 的有效标签位置。

正式 Full 配置：hidden 128、2 个 temporal layers、4 heads、128 anchors、dropout 0.2、batch 512、最多 40 epochs、patience 15。

## 2. 多尺度退化状态

`MultiScaleDegradationState` 产生 11 维状态：

```text
s_t = concat(
  SOH_t,
  x_t - x_(t-5),
  x_t - x_(t-25),
  x_t - x_1,
  visible_progress_t
)
```

绝对 CE/EE level 没有单独拼入状态，因为早期实验显示它们容易识别数据源。所有差分只使用可见前缀。

## 3. 前缀退化模式

`PrefixDegradationPattern` 从可见前缀计算 12 维 summary：每个物理变量的线性斜率、端点变化与相邻差分 RMS，加上 SOH 线性度、残差一阶自相关和恢复比例。它描述的是“前缀如何退化”，不是未来标签。

## 4. 状态条件时序块

Moirai token 先与“相对首 token”和“相对前一 token”的差分拼接投影，再进入 `DegradationConditionedBlock`。状态网络输出 attention/FFN 的 scale 与 shift：

```text
modulate(h; a, b) = h * (1 + 0.5 * tanh(a)) + b
```

调制层零初始化，因此训练开始时接近普通 Transformer，不会在第一步强行改变预训练表征。

## 5. 阶段金字塔与融合

`StagePyramidPool` 使用 `(1,4,8)` 共 13 个阶段 token 汇聚不同时间尺度；再与 mean token、多尺度状态 summary、pattern summary 拼接，得到全局 representation。该设计对应“退化不是平稳序列，不同阶段应保留独立证据”的假设。

## 6. 双坐标轨迹解码

`DualCoordinateTrajectoryHead` 同时产生：

- `a(t)`：绝对 SOH 坐标下的未来轨迹；
- `r(t)+SOH_K`：相对当前 SOH 的未来轨迹；
- `g(t)∈[0,1]`：由 anchor 插值得到的逐位置门。

最终输出：

```text
yhat(t) = (1-g(t)) * a(t) + g(t) * (r(t)+SOH_K)
```

相对分支的最后层零初始化，使初始预测靠近 `SOH_K`；门初始为 0.5。模型可以在绝对尺度与当前状态锚点之间按未来位置折中。

## 7. 模型对照与消融

| 名称 | 描述符 | 时序结构 | 解码器 | 当前 SOH 锚点 |
|---|---|---|---|---|
| A0-PM | generic physical input | generic Transformer | anchor MLP | 无 |
| A0-FM | 与 Full 同源状态/pattern 描述符 | generic Transformer | anchor MLP | 无 |
| Full | 多尺度状态 + pattern | state-conditioned + stage pyramid | dual-coordinate | 有 |
| PCSA-NoPattern | 与 Full 相同，但 pattern conditioning/fusion 置零冻结 | 同 Full | 同 Full | 有 |
| 历史 Final | Full 输出后再接有界 GRU residual | — | — | — |

`A0-PM → A0-FM` 近似衡量特征工程贡献；`A0-FM → Full` 近似衡量结构化算法贡献。它们仍是 retraining ablation，不是严格因果分解，因此不能把两个差值解释为完全独立、可加的因果效应。

## 8. 实现导航

- PCSA 主体：`src/models/moirai_battery_adapter/model.py`
- LoRA：`src/models/moirai_battery_adapter/lora.py`
- 训练/evaluation：`scripts/run_moirai_battery_adapter_probe.py`
- 论文单元调度：`scripts/run_paper_cell.py`
- 模型冻结参数：`configs/paper_models.json`
- 机制消融参数：`configs/mechanism_ablation_v1.json`
- 功能消融测试：`tests/test_mechanism_ablation.py`

## 9. 优势与风险

优势：显式利用退化阶段与当前状态；参数量不高于 A0-PM；每个模块都有可执行消融。

风险：描述符仍带有人工归纳偏置；dual-coordinate 在早期选定的三折消融中并非始终占优；较小数据集的估计方差大；Moirai generic pretraining 语料暴露无法由本仓库完全审计。
