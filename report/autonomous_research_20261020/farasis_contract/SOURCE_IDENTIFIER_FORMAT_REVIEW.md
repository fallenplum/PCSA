# RPT identifier 与 source 命名：既有缓存只读核验

日期：2026-10-21。**已发现明确表示差异：旧 10 例 RPT 表的编号全部带 `rpt` 前缀，sensor 编号为数值或缺失。冻结 reader 的零配对不能直接解释为数据缺标签、时间错或物理不一致。** 运行中的 reader、协议、旧/新结果均未改动或重启。

## 范围与可复核身份

只读原 10 例已冻结 RPT 白名单缓存中的编号字段，以及旧 `prefix_summary` 的 source/编号字符串；新坐标阶段仅读取已有 `RESULT.json` 且 events SHA256 与之匹配的已完成工件。本次快照完成病例为 P01、P02，其余运行中病例不读取。没有新 raw/XLSX 读取，没有使用容量幅度、误差、寿命或未来结果来选择规则。

每条原表标签、worksheet row、候选 canonical、来源与 source 原命名私有保存；私有核验收据 SHA256：`e2dee436d85cbe64cabb01baa71ff7fa318b499a98e79c97c4b95c02dc65db9f`。原缓存工件身份沿用 [SOURCE_PILOT_RESULT.json](SOURCE_PILOT_RESULT.json)。公开不列电池 ID、真实 source 名或私人路径。

## 直接观察

|对象|本次核验事实|含义|
|---|---|---|
|原 10 例 RPT 表|386 条编号全部符合大小写不敏感的精确 `rpt[0-9]+`；前缀与整数之间已观察分隔符均为空|此前“numeric”检查只覆盖 sensor，不能延伸声称表编号也是 numeric。描述中的 `rpt#` 的 `#` 表示整数占位，不是本次观察到的字面字符|
|sensor 既存块编号|旧 summary 与完成 P01/P02 的 step 块中，编号是数字整数表示或缺失；本次共见 100 个 numeric、913 个 missing 块引用|这是块引用数量，不是记录数或独立病例数。缺失编号不自动等于没有运行数据，不从 source 名反推补号|
|表编号重复|4/10 例有重复 canonical 记录；未发现同 canonical 对应多个不同原标签的情况|重复原表记录不能去重；capacity/DCR 或其他重复来源仍须保留。canonical 相同不等于唯一事件对应|
|source 名词法|旧 summary 与完成 P01/P02 合计 16 个不同 source 名均含 `rpt`；12 个含 CCCV 词、2 个含 DCR 词，均未含 `cycling` 词|这是该快照的命名支持，不代表全部病例。冻结 `rpt` / `cycling` 字面桶未覆盖这些 operating 命名差异，不能把转换计数 0 解释为无运行片段|

## 最小显式 canonicalization 建议

保持已有数值整数 canonicalization；仅新增本次证据支持的规则：

```text
对字符串先 strip 外围空白；fullmatch（忽略大小写）rpt([0-9]+)
→ 解析捕获的 ASCII 非负整数，保留原标签与规则名。
```

建议规则名为 `EXACT_RPT_PREFIX_ASCII_INTEGER_V1`。不依赖容量、时间邻近程度或模型表现。已有整数分支采用严格、有限、可精确判定的整数转换，不能用浮点近似把非整数“舍入成编号”；bool、负数、非有限值不自动作为正常编号。传感器原数值整数与数字字符串的既有行为须记录，不能悄悄修改。

目前没有必要把内部空白、下划线、连字符、字面 `#`、小数型前缀、全角数字或附加文本都加入新别名。`rpt[空白_-]*整数` 可以成为未来明确审定的注册规则，但本次实际只支持空分隔符；未观察格式应标 `UNSUPPORTED_FORMAT`，不自动继续扩大正则。

每条后处理记录至少保留：原表标签、原 sensor 编号、各自 canonical、所用规则/拒绝原因、原 worksheet row 与 source/step 块身份。零填充或大小写差异造成 canonical 相同，也不能把多条记录压成一条。

## 歧义与配对规则

- 空值/不可转换值保留 missing/unsupported；不从 source 文件名猜编号，不按 nearest-time 补号。
- canonical 后保留所有表记录和所有 sensor 块。若一对多、多对一或重复记录，结果仍为 ambiguous；不按容量量级、积分比值、误差或未来 SOH 筛选“最合理”一条。
- 原 exact basename 对应、RPT 编号相同、时间区间包含分别登记为证据。时间落在块内只说明定位兼容，不说明容量已发布、长放电已完成或唯一属于该 step。
- 没有 ID/文件名支持而只有时间包含的情况，可以单列 `TIME_CONTAINMENT_ONLY_ID_UNSUPPORTED` 作诊断，不能自动晋级唯一 capacity 事件或历史 anchor。
- 不把多条 capacity/DCR 共享编号称为数据坏；未唯一时继续保留容量/DCR候选及原因。

source 命名同样保留原串及词法证据。CCCV 可提示有待核对的恒流/恒压操作命名，DCR 可提示相应测试命名；**两者都不能单凭词法认证具体操作、非 RPT 老化段或完整测试。** `rpt` 与 CCCV/DCR 同时出现不应被单一排他命名桶抹去。真实 operating 支持仍需结合已经保存的电流、电压、持续时间、step 和缺口证据，不新增 raw 读取。

## 独立缓存后处理的边界

建议下一步仅对已保存 events 与旧 RPT 白名单做一个新 namespace 的后处理，冻结输入哈希、上述规则及输出哈希。原 JSONL/RESULT 不覆盖，不重新运行 sensor reader；可重建全部候选对应，不需要重读 raw。输出分别报告 representation 修复新增的候选、重复/缺失/unsupported、各类时间关系及仍未唯一的事件，不将“修正后有匹配”称为容量单位或真实完成时刻已认证。

优势是直接修复可核的表示差异且复用已有前缀；风险是修正键并不解决重复编号、缺失编号及 source 命名含义。**置信度：表示差异与本次格式计数为高；唯一 capacity/DCR 归属及 operating 含义仍未认证。** 本次新增 raw/XLSX 行读取、reader 修改/重启、训练、拟合、scaler 与模型样本均为 0。
