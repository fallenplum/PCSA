# MATR 原始策略资料恢复状态

**原先缺失的 72 个非 b4 候选电池，现已全部精确绑定原 MAT 文件中的 `policy_readable` 字符串。**本轮仍只训练冻结的 142 个 ISU_ILCC 电池；没有新增 MATR 模型、样本、划分或输入字段。

## 实际恢复结果

从三个原始 MAT 批次恢复 140 条未改写的策略字符串，以官方加载器的 `b{k}c{i}` 命名规则直接绑定原 HDF5 引用索引。映射没有使用未来寿命、容量标签、模型误差或旧混写 SOC JSON，也没有按近似数值猜配。

| 原批次 | 全批原策略数 | 原 72 个候选中对应数 | 正文 Range 字节 | 原完整文件字节 |
| --- | ---: | ---: | ---: | ---: |
| 2017-05-12 / b1 | 46 | 28 | 8,388,608 | 3,025,320,241 |
| 2017-06-30 / b2 | 48 | 27 | 8,388,608 | 2,007,331,155 |
| 2018-04-12 / b3 | 46 | 17 | 8,387,052 | 3,236,690,412 |

正文读取器限制每批最多 8 MiB；三次先行 1 KiB 可用性探测另记。实际原文件 payload 合计 **25,167,340 字节**（含 3,072 字节探测），没有下载 8,269,341,808 字节的完整三个批次。每个请求要求 HTTP 206、精确 Content-Range、稳定 ETag 和总文件长度；每个本地 Range 缓存块分别保存 SHA256。没有声称完成整 MAT 文件 SHA256 验证。

## 已解决与仍未解决的边界

- **55 条候选原策略**可通过既有严格两段快充 parser。该数字仅表示现有字符串解析合同可支持，尚未进行下一轮数据资格、分组可行性或训练。
- 其余 **17 条 b3 候选原串带 `-newstructure` 后缀**。原字符串已恢复，当前旧 parser 按未知 suffix 规则拒绝。没有静默删后缀、猜测其含义或扩大本轮家族规则；后续须独立核实该后缀的语义与处理器版本。
- 另外 **31 个 b4 / 2019 不兼容家族记录**不在本次三个批次的恢复范围，仍不加入本轮训练。
- 官方代码中的五个续测关系为 b2c7→b1c0、b2c8→b1c1、b2c9→b1c2、b2c15→b1c3、b2c16→b1c4。原 b2 对应策略只保存了 `80%)-3.6C` 或 `80%)-4C` 的不完整尾段，和 b1 尾段倍率一致，但**不据此宣称完整策略串相同**。保留物理 alias、原串及该限制，不将续测再计成新的物理电池，不拼接生成另一套策略。

## 证据来源与保存

原始静态元数据来自 [BatteryML 固定版本下载登记](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/preprocess/download.py) 指向的官方 MATR API；HDF5 索引到 `b{k}c{i}` 的规则和五个续测关系与 [同版本官方加载器](https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/preprocess/preprocess_MATR.py) 逐项对应。

工具只解码 `batch/policy_readable` 及其引用的 MATLAB uint16 字符对象，没有访问 HDF5 `summary`、`cycles`、`cycle_life` 或容量目标。固定 URL、重定向 asset URL、ETag、原文件大小、各 Range SHA256、140 条原串和对应索引均保留在用户约定 dataset 目录下新建的 `MATR_policy_metadata_20261029` 子目录，不覆盖已有 processed pkl。

另核查了 [Attia 作者补充表快照](https://github.com/petermattia/revisit-severson-et-al/blob/3a77c7d513126e921896315038d0f8f2645e440d/lifetime_charging_time/severson_et_al_SI_table9.csv)、[其索引导出代码](https://github.com/petermattia/revisit-severson-et-al/blob/3a77c7d513126e921896315038d0f8f2645e440d/generate_voltage_arrays.m) 和 [Geslin 作者协议索引表](https://github.com/geslina/Joule_2023_Perspective/blob/ba6452b032d16a8b46798425475116f8b4e639d7/data/dic_protocol_to_cell_idx.json)。补充表含寿命列且不直接给 processed bNc key，故其来源快照隔离保存；没有使用寿命匹配或把论文衍生表替代为原始策略真值。最终绑定完全使用原 MAT 静态引用和官方索引命名规则。

公开的 `results/raw_signal_strong_baseline_v1/METADATA_RECOVERY_STATUS.json` 只发布覆盖数、来源、ETag 和身份哈希；逐 cell 策略映射、Range 缓存和来源完整快照保留本地。置信度：原字符串及原索引恢复为高；`-newstructure` 的语义相容性未确认。

**本次资料补齐不构成第二来源实验，也不改变已冻结的本轮信息预算或结论范围。**
