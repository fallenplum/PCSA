# EIS缓存格式重放V2：人工验收

2026-10-21。**当前只有实现和人工验收；真实prepare/run、真实缓存数值解析、原始ZIP成员读取、模型/fit/context/优化及Git写操作均0。** V1真实失败及其冻结文件完全保留，不将V2实现或人工测试写成V1通过。

## 实际测试与修正范围

最终命令：`python -m pytest tests/test_eis_source_event_format_replay.py -q --basetemp .cache/autonomous_research_20261020/eis_format_replay_synthetic_tests_final`，现有tslib环境，**21/21 PASS，2.12s**。

首轮为20通过、1失败：人工监控误把NumPy保存新私有NPZ时的ZIP写入判成输入ZIP读取。仅修测试，明确允许新输出目录的写入而拒绝任何输入ZIP读取，生产脚本未因此变化。没有真实资源重跑或额外模型调试。

测试覆盖：六/四必需字段、单个可选末空字段及逐值同义；必需值缺失、额外非空/多空字段、空白行、BOM/错header、NaN/Inf拒绝；原单位/符号/记录顺序和时钟回退不改；prepare不做数值解析；第36个缓存哈希变化也在任何解析前停止；旧CRC状态不可豁免；全过程禁止调用V1解析器/run/读取器；8个cycle键不压缩；坏成员原字节保留、其余固定成员继续；单次CLAIM、公开JSON的LF和不含个体身份/数值。

## 工程边界

- `prepare --v1-private-root ... --private-root ... --public-root ...`只核协议固定V1代码/回执/锁、原选择和全部36个已CRC缓存的长度与SHA；保存独立V2锁与匿名prepare摘要。协议给出的V1失败身份不修改。
- `run --private-root ... --public-root ...`先将36个缓存原字节全部核验并留在内存，身份全部通过后才逐成员解析，不通过先解析部分成员来选集合；不打开原ZIP或新数据。数值解析单独计入V2，不沿用“全程numeric0”。
- 新代码只导入冻结自有V1的`member_statistics`和`compare_events`；这是一项格式解释修正，不是第二套独立数值实现。V1的统计、容差、时钟与积分限制保持原定义。
- 必需字段不补值，所有行保留；可选末空字段只是导出列表示差别。异常不用于删电池、换block或压缩cycle，也不形成预测样本/训练矩阵。
- 原字节副本、float64数组、逐成员统计/异常和比较全入`.cache`；公开仅匿名计数、状态、哈希。新输出NPZ使用ZIP压缩格式保存，但不读取原始ZIP；`new_ZIP_member_opens=0`指新增原始输入成员访问，不能误说连输出容器也没有使用ZIP格式。

## 定版身份

|文件|原始字节SHA256|
|---|---|
|`scripts/autonomous_research_20261020/replay_eis_source_event_format.py`|`aba59e6c6941137decff80658454520496539ec991e9eed1fad3660e4c750df0`|
|`tests/test_eis_source_event_format_replay.py`|`e047b2156665e04be76e6805fc30a25b6e3a935aa97f89c66b839144c3285828`|
|`EIS_SOURCE_EVENT_FORMAT_REPLAY_PROTOCOL.md`|`0ebb61b95b0474578c931e38ce18ab62694140b07bdf28dca5d9da5cb9f73cba`|
|继承的冻结V1源码|`71d82beba5390a5d6f844846eca07f9be952e114f24018f93f86b426e256d66c`|

优势是只修已明确的文件格式解释并在所有身份核对之后解析，旧失败和固定集合可追溯。风险是人工测试不能替代真实缓存解析，也不能认证全局物理时钟、事前命令、标准健康或数据全资源可建模性。真实执行仍须主执行者独立审查、prepare、发布核远端后单次启动；本文没有代为执行。
