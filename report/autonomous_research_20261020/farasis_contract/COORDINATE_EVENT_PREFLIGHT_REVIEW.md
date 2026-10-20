# 坐标与事件核验：独立执行前复核

日期：2026-10-21。结论：**PASS，限于固定十例source的有限坐标/事件语义核验。** 最终版本未发现阻止该范围执行的缺陷。本次未运行真实prepare/run，未读取真实Farasis数值，未修改被审代码、协议、人工验收、设计文件或旧pilot；仅运行人工测试并新增本复核记录。真实执行仍由root完成最终验收、提交推送后启动。

## 版本与验收

|工件|SHA256|
|---|---|
|scripts/audit_farasis_coordinate_events.py|31eb9c174ccadea6a70483befab3f780c2088f7946fded62ebf9e2d9bd44fb8c|
|tests/test_farasis_coordinate_events.py|7e6145b5abeb1e4ea1b1f74c3df4b2277f8d1e255335ff61b1e5ccdbbfd24c41|
|COORDINATE_EVENT_PROTOCOL.md|1cf6b52fc812ffde56846f26e6198718d0ecdd461049554c2df25fb7cfa4c543|
|COORDINATE_EVENT_ACCEPTANCE.json|34d09039f9415086300d9cc655b112bf351557caaeaceccf71e00d6f11170f4e|

当前源码、测试、协议哈希与人工验收记录一致。独立重跑同一必要测试集合：`python -m pytest tests/test_farasis_coordinate_events.py -q --basetemp=.cache/farasis_coordinate_independent_preflight`，**19/19 PASS，pytest 1.05秒**。未新增测试矩阵；本次训练、模型forward、optimizer更新、真实数据行读取均为0。

## 具体结论

|检查|结果|
|---|---|
|固定身份、角色、调用次数|原selection与旧reader SHA固定，十例及旧RPT缓存哈希重核；正式run不重选病例，非source在reader前拒绝。数值前独占claim，已有claim/attempt拒绝重跑；程序或身份失败停止剩余病例。|
|电荷计量|正负电流分别作端点梯形Ah，和除静态nominal得自有Eobs，无额外充放电折算除2。不把离散观测积分称EFC或连续真实电流积分。provided负counter只计数，不再决定停止或自动翻符号。|
|跨gap与边界|仅相同非缺失source、两端有限电流、0<dt<=60秒时积分；长gap、变source、未知source、缺电流不桥接。非正/不可比时间停止该例。step边界间隔不擅自分配给任一step，global暴露与step内积分因此不必相等。|
|事件与容量/DCR|首尾截断保留；下一块仅提供观测块候选边界。标准全放电、唯一容量对应及在线发布认证均保持false。按同编号/相同basename保留全部时间候选，不根据容量量级选极性、单位或唯一step；一对多不自动解歧义。|
|consumed缓存|Arrow按`batch.slice(0,used)`保存，未消费batch后缀不入缓存。时间异常触发行算已检查、已缓存的审计行，不自动成为合法模型输入。returned行/payload、consumed/cached行及物理read范围分别登记。|
|预算与失败凭据|固定1048576返回行及双512MiB边界未扩大。metadata阶段物理预算也记PARTIAL；无缓存则如实不可重放，不假称通过。预算/不确定状态继续其余固定病例；缓存重放不一致位于case异常处理内，保留当前CASE_FAILURE阶段与read-ledger存在状态并停止。|
|缓存重放|fresh入口使用同一个EventReducer，同时比较summary和规范逐块事件流SHA；可证明已消费原始流与保存缓存的重放一致。明确不是第二套独立数值算法。人工手算覆盖Ah单位、正负变化和60秒边界。|

此前草稿的metadata预算分类和case级重放失败凭据缺口已修复，并各由人工反例验证；没有因此增加真实读取预算或更换样本。

## 不能随PASS扩大的范围

- 新Arrow只有sensor白名单，无容量标签；它仍是**审计缓存**，不是模型features。事件JSONL及旧RPT缓存可能包含未来表容量/时间，仅用于此次语义对应。后续模型输入不得直接序列化整份事件结果、全RPT表、未来再访信息或全部审计行。
- 本阶段固定row cap、当前读到的nextsource或完整RPT表都不是已登记的预测cutoff。合法模型前缀、历史容量可得性和日历query网格仍需后续合同；缓存中的异常触发行尤其不能因“已缓存”而获合法输入身份。
- 候选闭合长step不证明标准容量测试或DCR类别；容量比值只是诊断，不能当单位换算/唯一匹配依据。第一块左截断、末块右截断及未观察到的事件均不被修复成完整事件。
- 返回Arrow payload在batch返回后检查，SDK内部codec/dictionary解码量不可精确观测；物理read硬限不包含另行执行的不透明整文件哈希。两者不能混称完全因果前缀I/O。
- 本PASS不认证作者EFC、RPT标准共同条件、上游容量值因果生成、在线发布时间或已获得可训练队列；也不授权训练、scaler、模型样本、outer或新矩阵。未知未来计划限制条件/反事实主张，不阻断这里的source语义核验。

优势是有限范围、固定来源、实际消费缓存可重放，以及不以provided counter的符号决定研究窗口；风险是观测块和表记录仍未形成唯一标准容量事件。工程与人工数值行为置信度为高，真实十例的可用性与事件含义仍待root此次实际执行后判断。
