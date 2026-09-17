# Cross-Chemistry Baseline Repair Report

## K=100 battery-macro MAPE (%)

| Model | Na-ion | Zn-ion | Chemistry-Macro |
|---|---:|---:|---:|
| iTransformer | 10.72 | 11.26 | 10.99 |
| BatteryMFormer | 22.11 | 19.23 | 20.67 |
| CPTransformer | 11.03 | 9.77 | 10.40 |
| Moirai-PCSA | 2.11 | 12.73 | 7.42 |
| Ours | 2.33 | 12.85 | 7.59 |

## 协议与审计结论

- 三模型各 3 seed 的 Li-only validation 均完成，`test_accessed=false`；Na/Zn 仅在 checkpoint 固定后 sealed inference。
- 本次三类 baseline evaluator 均读取同一 canonical Na/Zn arrays；Ours/Moirai 数值沿用既有 zero_shot_v1 结果，尚未在本目录重跑。
- BatteryMFormer target-independence：Na/Zn 各 5 节电池均通过，最大差异 < 1e-7。
- CPTransformer seed3407：训练/验证 loss 无 NaN/Inf，test loss 为空；判定为优化不稳定而非实现崩溃。
- **BatteryMFormer 三 seed 的 architecture/config 不一致（CONFIG-LOCK-FAIL）**，其聚合结果只能作为诊断，不应宣称为严格 locked-config baseline。
- 历史项目曾在旧协议中使用 Na/Zn 做开发；本轮训练虽 Li-only，但不能声称完全无历史污染。

## 初步诊断

K=100 下，Ours 的 Na-ion battery-macro MAPE 约 2.33%，优于三类基线；Zn-ion 约 12.85%，与 iTransformer 11.26% / CPTransformer 9.77% 同量级。当前数值更接近 **CASE-D（Ours competitive，Zn 仍存在任务级难度）**，但由于配置锁失败且 Ours/Moirai 未在本目录重跑，比较严格性为中等置信度。

完整逐 seed、prefix 与审计文件见同目录 `results/` 与 `audit/`。
