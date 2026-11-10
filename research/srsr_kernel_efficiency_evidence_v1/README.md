# SRSR 局部选择核与推理成本证据

本轮完成零新增训练分析，交付真实算子核、预测收益关联与统一推理成本。结论和边界以中文报告为准。

- [最终报告](FINAL_REPORT_ZH.md)
- [真实局部核与收益关系](KERNEL_INTERPRETATION.md)
- [推理协议](EFFICIENCY_PROTOCOL.md)
- [成本数据](EFFICIENCY_SUMMARY.csv)
- [历史结果更正](PRIOR_RESULT_CORRECTION.md)
- [执行身份与计数](EXECUTION_LOCK_AND_RECORD.json)

## 复算与代码

`code/` 保存本轮执行器、独立数组核验、统计及绘图。`executed_model_snapshot/` 保存实际执行模型的关键字节快照，文件哈希见 CODE_IDENTITIES.json。旧训练项目保留其数据和完整依赖，snapshot 用于模型实现审查。服务器工作目录没有可用 Git 身份，本轮以文件 SHA、认证 checkpoint 和 source archive 数值恢复建立执行链。

推理复算需要私有 portable bundle，其中包含同一输入／scaler、state_dict 和完整冻结项目源码。`code/export_cost_bundle.py` 从授权数据环境导出该包。运行 `code/run_local_efficiency.py --root <private_portable_root> --output <private_result_root> --model SR-111 --device cuda`。比较各模型时使用同一个 root 和固定计时配置。真实 source 核分析使用 `code/run_kernel.py`，完整评分复核使用 `code/verify_frozen_sources.py`。

公开 runtime 将服务器私有阶段位置替换为 PCSA_NORM_FUSE_PRIVATE_ROOT 环境配置。公开 exporter 补全所有认证官方文件，包含第一次运行缺失的 shell 配置。两项可移植性修复和原执行 SHA 均列入 CODE_IDENTITIES.json。其它模型数学与评分代码保持相应快照身份。

聚合图可以使用公开 JSON 独立重画。`code/audit_kernel/plots.py KERNEL_ATLAS.json figures` 生成核图。`code/audit_kernel/association_plot.py` 与效率绘图器提供 CLI 参数说明。依赖为 NumPy、SciPy、PyTorch、matplotlib，实际版本见各 timing_receipts 环境字段。

## 数据与公开边界

公开内容为源码、哈希、脱敏聚合报告、技术计时样本与图。私有原始 VIQ、checkpoint、逐电池标签、逐电池预测、凭证和服务器私人路径保留在授权本地／服务器环境。关联表中的来源与外折支持共享电池，重采样按不同电池聚类。

历史 supplemental 报告的更正已与该目录一同发布。80 个新增 native 单元的原准确率不再用作正式跨模型排名，本轮没有修复其训练轨迹。
