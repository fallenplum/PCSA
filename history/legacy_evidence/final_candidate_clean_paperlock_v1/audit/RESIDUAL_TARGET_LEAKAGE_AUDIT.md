# Residual Target Leakage Audit

- 允许：训练折未来 SOH 仅作为残差适配器监督目标。
- 允许：验证折未来 SOH 仅用于固定配置下的 early stopping / checkpoint selection。
- 禁止：测试折未来 SOH 进入训练、选择、路由或归一化统计。
- 部署前向：只读取 K=100 可见历史 token、冻结 Full-PCSA 轨迹和 GRU 历史状态。
- 修正：`final_real_soh = full_pcsa_real_soh * (1 + 0.08*tanh(raw_correction))`。
- 已排除：任何直接读取真实未来轨迹构造部署期 correction 的旧实现。

结论：代码接口本身无测试目标输入；最终 gate 仍取决于 9-cell split/lineage 和 one-shot 审计。
