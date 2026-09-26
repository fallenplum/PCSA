# CPTransformer-PCSA Component Map R1

## Scope

这是配置/源码审计，不是新增训练，也不把跨 backbone 数值增益拆分成单模块因果证据。审计对象是 `configs/cptransformer_pcsa_comparison.json`、`scripts/run_paper_cell.py` 的 `head_command`，以及 `src/models/moirai_battery_adapter/model.py`。

| 组件 | CPTransformer-PCSA 配置/源码证据 | 当前判定 |
|---|---|---|
| pattern | `adapter_variant=stage_conditioned_pattern`；默认 `pattern_mode=on`；`PrefixDegradationPattern` 输出 12D | **包含** |
| state modulation | `DegradationConditionedBlock`；默认 `state_modulation_scope=both`；11D `MultiScaleDegradationState` 进入 attention/FFN conditioner | **包含** |
| state summary | `stage_conditioned_pattern` 默认 `use_state_summary=True`；summary projection 加入 fusion | **包含** |
| Stage Pyramid | `StagePyramidPool` 始终实例化并用于 representation | **包含** |
| DualCoordinate | `trajectory_decoder=dual_coordinate` | **包含** |
| current latent | `cycle_tokens` 进入 `delta_projection` | **包含** |
| first latent delta | `cycle_tokens - first` 进入 `delta_projection` | **包含** |
| previous latent delta | `cycle_tokens - previous` 进入 `delta_projection` | **包含** |
| last-SOH anchor | `trajectory_baseline=last_soh`；dual-coordinate head 要求 baseline | **包含** |

## 选择协议修复

原 `head_command` 将 `selection_metric` 硬编码为 `family_macro_mape_percent`，与 R1 的 K=100 主指标冲突。已改为读取 `CPTransformer-PCSA.selection_metric`，配置锁为 `context_100_mape_percent`。外测仍由 `--skip-test` 封存到 validation lock 后再单独打开。

## 结论边界

**CONFIRMED FACT：** CPTransformer-PCSA 是包含 pattern、state modulation、state summary、Stage Pyramid、DualCoordinate、latent absolute/first/previous deltas 和 last-SOH anchor 的整体 structural package。

**不能推出：** 已有 CPTransformer-FM→CPTransformer-PCSA 增益不能单独证明某个 state 子模块有效；F4 matched-state controls 仍是必要证据。

**HYPOTHESIS ONLY：** 若跨 backbone 增益稳定，可能来自这些组件的交互；当前没有足够证据排序其单独贡献。
