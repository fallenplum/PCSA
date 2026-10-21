# EIS固定源事件：实现与人工验收

2026-10-21。**仅实现及人工验收；真实prepare、真实run、真实ZIP成员/数值读取、作者代码执行、模型/fit/context/优化和Git写操作均0。** 这不是两源电池真实资格结果。

## 已执行验收

命令：`python -m pytest tests/test_eis_source_event_qualification.py -q --basetemp .cache/autonomous_research_20261020/eis_event_synthetic_tests`，使用现有tslib环境，**20/20 PASS，1.27s**。只用独立人工表格、微型ZIP及人工旧阶段回执；测试用临时常量绑定这些人工资产，不是生产入口的替代来源或fallback。

覆盖的实际风险包括：缺预定step而后block存在仍拒绝补选；重复事件/另channel歧义；单文件/总声明预算在任何payload前阻断；末空列、单位名和BOM不符；NaN/Inf/非数值字段拒绝；时钟倒退原数组不变；mA·s/3600到mAh的解析对照；跨rest不合并正电流run；频率重复及负虚部符号不平均；缺解析组件仍保留8个固定cycle键、不跨缺组件比较时钟；精确/容差网格区分；全固定集合继续并保留失败原字节；CRC失败不换成员；header身份变化在开成员前拒绝；单次CLAIM拒绝重跑；公共JSON采用LF且不含人工cell名、路径或容量值。

## 接口与保存边界

- `prepare --archive-root ... --header-root ... --private-root ... --public-root ...`：只复用已完成header选择的固定两个source及normal block，绑定旧选择/回执SHA、归档获取、当前中央目录、协议/脚本/测试身份；全部36成员存在、无歧义且预算通过后保存新锁。此入口本次未对真实资源运行。
- `run --private-root ... --public-root ...`：一次CLAIM；重验上述绑定，逐成员只完整读取一次。解析或CRC失败保留原/部分返回字节及私有错误阶段，继续其余固定成员，末尾汇总；不自动重试、补行、修时钟、改选或压缩cycle。
- 私有目录强制位于仓库`.cache`，保存选择/锁、完整返回raw、float64原始数组、逐成员记录及事件比较；公开目录强制位于`results/autonomous_research_20261020`，仅写匿名计数、状态、哈希和范围限制。两个入口不包含Git或联网动作。
- 复用此前已完成的整ZIP SHA/长度/MD5记录，本入口**不重新计算整ZIP哈希**；另核文件size/mtime和当前中央目录/旧回执哈希。锁显式登记`fresh_whole_archive_hash_computed=False`，不得将此改称又做了一次整档验证。完整读取只检查本次固定成员触发的CRC，不testzip其他成员。
- 原time/s倒退不修补。放电电流积分是每个连续负电流且ox/red=0段的**原记录顺序有符号梯形积分**；若原时钟回退，该数值不认证物理电荷通量。容量末值/增量及其差只私有描述，不按误差阈值删例、取模或选极性。跨文件时钟关系仍不认证全局物理时钟/在线发布时间。

## 当前身份

以下为原始文件字节SHA256，真实执行前仍需主执行者完成独立审查、元数据prepare、发布及远端核验；本文件没有代为执行。

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/qualify_eis_source_events.py`|`71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c`|
|`tests/test_eis_source_event_qualification.py`|`e0d7731ed82d1c0d7b4882e2b6237998eaf33efa2a66a921881600ba304c1477`|
|`EIS_SOURCE_EVENT_QUALIFICATION_PROTOCOL.md`|`dffeeb42478d5ccb88a8964e6f3923aa33cb08c1f28bd3f3b8aef0def31709d9`|

优势是固定成员、缺失与异常原样保留，以及在真实数值读取前覆盖主要I/O/事件边界。风险是人工测试不能证明真实schema/时钟、程序命令或数据可建模性；本次不作这些结论，也不产生训练预算。
