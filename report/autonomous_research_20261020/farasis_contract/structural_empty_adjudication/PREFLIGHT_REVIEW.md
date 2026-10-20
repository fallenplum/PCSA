# 三格结构空白技术归因：独立人工验收

日期：2026-10-21。**PASS，限代码与人工验收；尚未读取真实工作簿，不代表目标三格已证明为空。** 未运行真实prepare/run、fit、优化器或Git；旧资格STOP、32例、原缓存与原192次未启动状态均保持。

|文件|SHA256|
|---|---|
|`scripts/adjudicate_farasis_structural_empty.py`|`acc4e9d0686547ef82ff228a3ebf2395e6cb41d3bd4b358f621ce0aaa14f98bf`|
|`tests/test_farasis_structural_empty_adjudication.py`|`7d236c3b89d4842312419e3178b319c659f3ccd3266b0143611d55fb6b5b5902`|
|`structural_empty_adjudication/PROTOCOL.md`|`7c589c403ef0d6d49d4c9564963e9ac55a66efcd38856aa91f535290324f4091`|
|`structural_empty_adjudication/ACCEPTANCE.json`|`aa8a8c35c7e17abd4f32b79100680df067f63f4087cfd967108f29072f3ea1ea`|

独立执行既有合成XLSX测试：**20/20 PASS，0.92秒**。真实XLSX打开数为0，合成工作簿仅在隔离人工目录生成和读取。

- prepare只从旧source锁固定F07唯一RPT文件、角色与已登记前三字段/列序，绑定旧STOP及代码/测试/验收身份，不打开真实XLSX。run先核相同源身份、路径、字节数和完整不透明SHA，再仅打开这一工作簿；单次CLAIM、失败留存、不自动重试。
- 实际登记范围是**3个核名header格A1/B1/C1，加3个目标格A15/B15/C15**，不是只处理3个地址。首sheet须与旧元数据一致，header必须精确匹配，不能搜索别列。XML流可以经过完整worksheet，但仅收集这六格及其所引用SST索引的文本；其他格不保留值或作日期/数值转换，不调用旧全表reader或_header。
- worksheet XML大小及累计读取不超过16MiB；workbook/rels/需要的SST辅助XML累计不超过1MiB。辅助成员在打开前按已读加file_size预检，累计超限不先读末成员再探测。工作簿opaque SHA读取另外登记，不冒充只有六格字节经过I/O。
- 仅原始值None/严格空字符串且无任何公式时可判EMPTY。absent、纯样式和显式空内容分别保留；不能依据旧parser产出null判空。空格、零、nan/None字面、坏日期、错误字符串等非空内容均停止；空公式和共享公式即使缓存空也停止。选中SST原字符串直接保留，不做数值/日期转换。
- 选定row1/15内每个cell先核规范明确地址及row一致；缺失/未知地址不能伪装目标absent。重复目标格/row、坐标错位、未知类型、未解析引用、歧义sheet或不完整XML均fail-closed，不猜位置。
- 原始单元格字符串只私有保存，公开只输出空/公式/样式等标记、读取计数与SHA；不能将未读其他列称为整行全空。结果名STRUCTURAL_EMPTY_NON_OBSERVATION仅是目标三字段的技术证据，不是旧产品门禁PASS、在线观测认证或任何后继拟合授权。

优势是能将原始空内容与解析失败分开，并保留原STOP的事前约束；风险与范围是只认证这三个字段及明确的无公式条件，不认证整行、全表产品或预测可行性。实现审查置信度高，真实三格状态待根冻结后的一次有界执行确定。
