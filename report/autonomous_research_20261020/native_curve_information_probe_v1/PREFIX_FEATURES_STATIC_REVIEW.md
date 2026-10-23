# 原生曲线前缀变换：纯内存工程验收

状态：**合成人工输入验收通过；未读取真实前缀、标签、预测或权重；新增正式训练为 0。**

新入口 `scripts/autonomous_research_20261020/native_curve_prefix_features.py` 的 `transform_native_prefixes(rows, source_scaler)` 只接收已由调用者绑定来源的前缀数组与旧 source scaler。它复用既有 `_prefix_rows`、`_pure_modules` 和 `_source_scaler_valid`，再调用原 `upstream.apply_source_scaler`。不拟合、更新或回写任何统计，不从磁盘装载数据，不接触 future/target/grid_time 等额外字段。输出仅有标准化 `RAW`、`point_valid`、`coverage`、`S`、`soh_encoded`、`z100`；身份和 role 仅用于 schema 验证，未成为数值特征。anchor 保持 encoded 第 99 号记录，本入口不生成预测或叠加 anchor。

这里的“无数据文件 IO”不等于 Python 导入零 IO：继承的 `_pure_modules` 必须读取两份纯源码并核对既有 SHA 后导入。这项读取不包含缓存、标签、预测或权重。测试额外在已完成纯源码绑定后禁止 `np.load/save/savez` 与 `Path.open/read_*`，确认数值变换不再访问文件。

本入口要求 100 条记录、原五字段的精确 shape/dtype、显式 point mask、coverage 一致性和 encoded SOH 一致性；无效点的 NaN/Inf 在标准化前屏蔽且输出为零。所有输出为独立数组，不修改输入与 scaler。source scaler 进一步要求原九字段精确 schema、train role、原 rules、64 位小写十六进制 ID 摘要、合法统计及可表示的 float32 尺度。**摘要语法通过不等于实际来源已绑定**，实际数据/划分/scaler 哈希必须由根执行程序在独立读取锁中核验。

当前 C-native 的显式点支持与旧 L 的信息边界不同。本 helper 不读取或认证 `grid_time`，不将存储区间解释为真实 SOC，也不宣称物理时钟、积分守恒、精确电化学状态或原始测量精度已获得认证。

## 实际验证

仅运行新测试文件：

```text
python -X utf8 -m pytest tests/test_native_curve_prefix_features.py -q -p no:cacheprovider
31 passed in 0.30s
exit_code=0
```

31 个测试实例全部使用人工数组及手写 source 统计，不调用真实统计拟合、torch 或 optimizer，不使用默认 tmp_path。覆盖原变换的 RAW/H/anchor 精确一致、输入与 scaler 不变、全缺失、部分缺失 NaN/Inf、未批准字段毒值、99/101 条及缺字段拒绝、mask/coverage/history 不一致拒绝、非法 source-fit 身份与尺度拒绝。旧 helper 仅用于人工 scaler 下的 transform 对照，未重新运行旧资格测试或原执行脚本。

| 新文件 | SHA256 |
| --- | --- |
| `scripts/autonomous_research_20261020/native_curve_prefix_features.py` | `9ac969cf9e5e8af4c15d11f56de21402a4aacfcaab738ce96df1eccdce91e2a1` |
| `tests/test_native_curve_prefix_features.py` | `c2b3be4eeb4cf878cd4750fe0affdcf629464bdda77f84bbbea38b06cef0a13c` |

本验收只证明合成输入接口与变换约束，没有证明真实数据绑定完成、RAW 提供预测增量或模型有效。没有生成正式训练矩阵、读取真实数据或执行 Git 操作。
