# 技术归因v2：独立人工验收

日期2026-10-21。**PASS，仅实现与人工验收；真实v2工作簿未读取，未运行真实prepare/run、fit或Git。** 旧产品STOP及首版CLAIM/FAILURE保持；首版实际失败触发原因仍unknown。

|文件|SHA256|
|---|---|
|`adjudicate_farasis_structural_empty_v2.py`|`12d96b4cd5cb488e2f9b485b52704eb02468d8554ecabdb2fa9c07048e6ad42f`|
|`test_farasis_structural_empty_adjudication_v2.py`|`238783aa22834b081f8f317336e998a05e6d66a1c428b9b9cd77831199c915aa`|
|`structural_empty_adjudication_v2/PROTOCOL.md`|`1272ceda495ce1bff6bc0632ed676ff181742d25b0e1a4d143dcf8009e8ef828`|
|`structural_empty_adjudication_v2/ACCEPTANCE.json`|`bd6e74e202942d4298511d53cb19e68e013e0c3a992107e5b19d83982cbdbd8d`|

独立运行既有合成XLSX测试：**17/17 PASS，0.77秒**。真实XLSX/预测/目标数值读取、优化器更新及拟合均为0。

- 静态确认旧schema保存header名称列表而非列字母；首版据此固定A/B/C缺乏元数据支持。旧_header本身保留原字符串，角色识别另用normalize_header，不能无证据将实际失败归因于strip或列偏移。
- v2先收集首行最多64个header元数据，按三个注册原名各精确唯一定位列，再第二pass只收row15相应三格。leading absent/gap及稀疏ZZ列人工case通过；64是已收集header格数，不是列序号上限。第65格停止，不截断后宣称唯一；不strip/casefold或拓展别名。
- 首行/目标行未知地址、重复或不一致坐标、字段不唯一、header公式均停止。关系路径支持已登记的相对、绝对及反斜杠标准化形式，仍拒绝外部/不安全路径；这不是认定原失败由路径触发。
- 两次worksheet pass合计16MiB、workbook/rels/每次SST合计1MiB，在member打开前预检并逐流计费；重复pass与SST重读不重置预算。read(0)只作类型探测，不计字节也不充当真实EOF。其他行值不收集/转型，内部XML字节经过解析器不被冒充零I/O。
- 目标仍须原值None/严格空字符串且无任何公式；非空字面、空白字符、错误/坏日期、零和共享公式不因解析为null获得豁免。absent/style-only分别登记，不能推断未读其他列全空。
- 新namespace只允许再一次工作簿尝试，连旧版最多2次；绑定旧STOP、源公私锁、首版公开失败及私有CLAIM/FAILURE/LOCK。实际读取阶段错误在finally保留部分ledger，私有保存str(error)，公开只有脱敏码/阶段/计数；失败不生成EMPTY证据或自动重试。

优势是去掉无依据的列位置假设并补齐失败留痕；限制是一次三字段技术取证，不能认证整行、全产品或健康机制。即使真实结果为STRUCTURAL_EMPTY_NON_OBSERVATION，也不是旧门禁PASS，更不启动原192计划或后继拟合。工程人工验收置信度高，真实三格状态未判断。
