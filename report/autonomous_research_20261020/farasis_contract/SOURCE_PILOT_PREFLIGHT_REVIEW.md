# Farasis source pilot 独立执行前复核

日期：2026-10-21。复核者：ML methods agent。结论：**PASS，范围仅限已登记的有限 source 数值语义审计；未发现阻止该范围执行的缺陷。** 本次未运行真实 prepare/run、未读取真实 Farasis 数值、未修改被审脚本、协议、测试、验收或任何既有冻结代码。

## 被审版本与人工验收

|工件|SHA256|
|---|---|
|scripts/audit_farasis_source_prefix_pilot.py|cbdd830104a9bccbf9364652acf422332f87b5bd99567ef0f35aa7654b73f57b|
|tests/test_farasis_source_prefix_pilot.py|cc06b6fceb95282baf9cac64a36ba96bd6f0e26862c55d2597a6d3478ffc774a|
|SOURCE_PILOT_PROTOCOL.md|99f73b3101b63793b28ca5f6884935133d7c8f12578d40736943de4907087a31|
|SOURCE_PILOT_ACCEPTANCE.json|6b4f350965b85cd7bfb49b0146bf0120af1391b11611483068e79007d255f43b|

验收文件记录的源码、协议及测试哈希与当前版本一致。独立运行仅含人工工件的原测试：`python -m pytest tests/test_farasis_source_prefix_pilot.py -q --basetemp=.cache/farasis_source_pilot_independent_preflight`，**30/30 PASS，pytest 1.42 秒**。本次优化器更新、拟合、模型 forward、真实数值访问均为 0；未另增测试集合。

## 五项检查

|检查|结论与依据|
|---|---|
|数值解码前身份与角色|正式 run 先重新核验冻结 selection、manifest、schema/static 身份及全部库存文件哈希；两种数值 reader 在路径/数值访问前拒绝非 source，随后重核对应文件哈希。sealed 仅参与不透明文件身份检查，不进入数值 reader。|
|单次 claim 与失败凭据|`EXECUTION_CLAIM.json` 使用独占创建；claim 或 attempt 已存在即拒绝重跑。首次数值读取前写 RUNNING。RPT 与 sensor 位于同一逐例异常处理内，当前 `.FAILED.json` 保存相应阶段及部分读取 ledger，总 attempt 记录真实完成数并停止；没有自动换例或重试。|
|先选后读与固定队列|选择只使用原 source 角色、类型、group/cell 的固定哈希、事前记录的 update/missing-aging 元数据。每类型一例，最多补两例，最多十例；无按容量、覆盖、寿命、schema variant 或失败结果重新选择的路径。|
|counter 与停止|使用提供的累计放电字段除静态 nominal Ah，原绝对 50 目标不变；首 counter 与描述性 offset 均保留。缺失/非有限、负值、倒退/复位及首观测已达 50 均停止该例并标 uncertain，不拼接、清洗、重归零或据量级换单位。|
|预算及 Arrow 限界|固定 8192 行 batch、最多 1048576 返回行；物理 read 在调用前受 512 MiB 硬限。返回 Arrow payload 的 512 MiB 检查在 batch 返回后执行，超额批不入统计；不宣称约束 SDK 内部全部解码量。RPT 限 4096 行、16 MiB worksheet member；协议明确不等于整 XLSX/SST 总 I/O 上限。|

## 优势与剩余风险

优势是原角色和来源绑定、有限 source 队列事前确定、失败不会触发替代样本，以及已经修复上轮指出的 RPT 失败凭据缺口和 Arrow 行数表述。

保留以下边界，不将其包装为已完成的科学验证：

- 本审计可以完整读取所选 source 的白名单 RPT 列作语义核验；这些未来容量不能据此成为前缀模型输入。容量字段同义性、RPT 完成/发布时间及真实物理单位仍未认证。
- suffix 检查只证明当前 reducer 对已消费前缀后的追加/删除不敏感，不证明 provider 累计字段或容量标签的上游因果性。
- Arrow 的返回行/payload、Python 实际检查行与物理 read 范围是不同量；codec/dictionary 的全部内部解码量不可由该 API 审计。物理字节预算也不覆盖之前单独执行的不透明整文件哈希。
- `worksheet_XML_bytes_read` 当前计量带 MeasuredXML 的白名单行解析 pass；首次 header 读取、shared strings 和 workbook XML 的 I/O 不在该计数内。它可证明该 pass 的部分读取，不能作为整工作簿或所有 XML pass 的累计 I/O 凭据。此项不改变有限 source/白名单范围，后续报告须保留该计量边界。
- updated 文件只核身份，不能声称完成版本数值对应；最多十例不代表所有 source，更不能替代严格前缀预测合同或泛化实验。

对代码范围、哈希一致性与人工行为的判断置信度为高；对真实数据单位、工况、测试完成与可预测性的判断仍为未验证。本 PASS 不启动实验、不认证未来完整控制计划、不解除 sealed 访问限制，也不授权训练、outer 或新模型。真实执行和最终语义判断由 root 在完整复核后负责。
