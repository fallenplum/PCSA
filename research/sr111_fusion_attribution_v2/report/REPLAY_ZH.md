# F0归因验证复算

本轮配置和12行运行清单在 [SPEC.json](../../../configs/sr111_fusion_attribution_v2/SPEC.json) 与 [UNITS.json](../../../configs/sr111_fusion_attribution_v2/UNITS.json)。原实验工件绑定到 `53d1ec3bee794a6e5de976f9e3a71c561fe02ad9`。F0入口读取上一轮私有工作区中的认证未训练初始化及冻结train/val角色缓存，使用相同源码与评分器。默认父工作区为相邻的 `_sr111_physical_observable_record100_v1`，可通过环境变量 `PCSA_FUSION_PARENT` 指定已有工作区。

在独立运行目录使用PyTorch 2.4.1+cu121与NumPy 1.26.4。首次完整运行可用以下入口。正式训练会保存每次成功更新的恢复状态。

```powershell
python -B -m scripts.sr111_fusion_attribution_v2.run --stage all --resume --device cuda:0
```

实际分配为本机两单元与Linux十单元。独立运行对应 `--stage source --unit <登记单元名称>`。采集含完整模型、优化器、RNG、恢复历史、源预测和成功更新账本的认证工件后，依次执行源审计、统一封存、评价与对比。目标入口核验12份源训练回执、选中权重与原目标支持。

```powershell
python -B -m scripts.sr111_fusion_attribution_v2.audit_fits
python -B -m scripts.sr111_fusion_attribution_v2.run --stage seal --resume
python -B -m scripts.sr111_fusion_attribution_v2.run --stage evaluate --resume --device cuda:0
python -B -m scripts.sr111_fusion_attribution_v2.run --stage final --resume
```

已认证的完整训练和评价通过原回执复用。S0单独入口为 `--stage s0 --resume`。源审计、S0及最终配对分析各自保留执行回执。缺少私有工件时，可用公开域、种子、时距聚合表核对报告中的比较。

本轮公开目录按文件原字节保存。父轮公开工件若来自Git规范化文本，应先按父轮的恢复清单在独立运行目录恢复其认证字节。原始数据、权重和逐电池数组保存在私有目录。[父轮文本恢复说明](https://github.com/fallenplum/PCSA/blob/53d1ec3bee794a6e5de976f9e3a71c561fe02ad9/research/sr111_physical_view_v1/report/RUNTIME_TEXT_IDENTITY_REPLAY_ZH.md)
