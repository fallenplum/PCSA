# Resource Split Pre-patch Audit

> **历史补丁前审计**：不是当前运行状态。当前矩阵与协议见根目录 README 和 `status/`。

审计日期：2026-09-08。

## 已锁定事实

- `MANDATORY_MODELS` 顺序为 DLinear、CPMLP、PatchTST、iTransformer、CPTransformer、BatteryMFormer、A0-PM、Full、Final。
- 种子固定为 42、2024、3407；Li LODO 索引包含 10 个外层留一数据集，因此全集为 270 cells。
- cell 路径固定为 `outputs/li_lodo/<dataset>/<model>/seed<seed>/`。
- 单 cell 已写入数据、split、配置与主产物 SHA256；`run_paper_cell.py` 已写 `formal_table_eligible`，且带 `--epochs` 的 smoke 为 false。
- 现有 smoke 审计中的 DLinear 与 A0-PM 均为 `formal_table_eligible=false`，不会进入正式统计。

## 补丁前缺口

- 编排器没有 `--group`，服务器和本机不能按资源职责拆分。
- 编排器的 `done()` 尚未把 `formal_table_eligible=true` 作为续跑命中条件。
- 没有小结果包的导出、哈希校验、路径穿越防护与无覆盖导入工具。
- AutoDL 手册仍使用全 270-cell 命令，存在服务器误跑 Moirai/paper models 的风险。

本次变更仅修补资源编排、恢复判定、结果传输和审计层，不修改数据划分、训练配置、模型结构、目标、指标或正式 epoch。
