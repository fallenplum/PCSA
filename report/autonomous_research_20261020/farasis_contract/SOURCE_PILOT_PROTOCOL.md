# Farasis source 数值语义 pilot（2026-10-21，未执行）

本阶段只判断固定 source 小子集是否足以建立**后续**严格前缀研究合同。不是预测实验，不拟合参数、scaler，不生成模型样本，不选择模型或窗口。现有 C-v1 训练与评估完全独立。本文件与新审计器将在 prepare 收据中绑定 SHA256；本文件不能视为实数据验收已经完成。

## 身份、角色与先选后读

输入是 schema attempt2 已完成的私有 `PRIVATE_AUDIT_MANIFEST.json`，SHA256 `07c9487ead8632352a71e3e64bee5bc6a086364d9a9675edea57e6e46ad5e151`。固定 schema reader SHA256 `489760693b438088d3e2aa8ed62bb66a062c28de3c51c08699cb13e036056314`。静态证据沿用 [STATIC_PROTOCOL_EVIDENCE.md](STATIC_PROTOCOL_EVIDENCE.md)，SHA256 `96a517dcfbce7f0d15bb61f86daacf33190391c9e90713d1d1d4fcb093e45645`，不改这些既有文件。

只接受原 schema access partition 的 `source` 角色。sealed 或未知角色进入任一数值 reader 时立即拒绝。原 30 source / 7 sealed 分组规则、seed 和全部身份不变。prepare 和 run 都核验原小文件及 manifest 全部 Parquet/RPT/updated 文件的大小与不透明整文件 SHA256；sealed 在这里仅有文件身份读取，永远不进入数值 reader。它不创建新预测 split，也不抹去历史开发暴露。

选择 seed 固定为 `PCSA_FARASIS_PREFIX_SEMANTIC_PILOT_V1_20261021`。对每个 source 元数据记录计算 `sha256(seed + '|cell=' + cell + '|group=' + group + '|type=' + type)`，每个已发表类型取哈希最小者，共 8 例。若存在 documented updated candidate 属 source 且未选入，再加 1 例；若 source 有 documented missing-aging class 而当前未覆盖，再取此类哈希最小者加 1 例。最多 10 例。不得依据数值、寿命、容量支持、schema variant、错误或结果重选。

`--prepare` 先存私有 `source_pilot/SELECTION.json`，公开只保存 hash、类型计数、总数、代码/协议/manifest 身份；0 数值。`--run-pilot` 重新核验选择和身份，随后才读取数值。真实 IDs、locators、记录值、时间和每例 ledger 只保存在 `.cache`。不得在公开报告中列出电池标识或私人绝对路径。

## 固定数值边界

1. RPT 工作簿只捕获已登记的唯一编号字段（`RPT Number` 或 `rpt`）、唯一容量候选（`discharge_cap` 或 `discharge_ah`）、`time_stamp`、可选 `time_stamp_dcr` 与用于定位的 `file_name`。双编号或双容量候选继续拒绝歧义。允许所选 source 的这些列全部行作语义审计，最多 4096 个记录行、单 worksheet XML 最多 16 MiB；超过停止，不自动扩大。XML/ZIP 与共享字符串字节可经过 I/O，但非白名单值不会收集、解码或参与判断。`efc life`、`is_outlier`、`s`、容量损失百分比、DCR 数值及额外 median/population 字段均不读取。
2. 两种容量字段保留原名和原值，分别报告与 SI 静态 nominal Ah 的比值作为**单位/量级核查材料**，不乘除推测单位换算，不宣布二者语义一致。nominal 只取 SI p74 Table S1 的类型常量，不以未来容量、初始容量拟合值、EOL 或寿命归一化。DCR 与容量字段只按字段/时间分离；未读 DCR 数值，不能据此验证完整 DCR 定义。
3. 时间字符串原样保留。明确的 XLSX 数值时间按工作簿 1900/1904 日期系统解码，时区未知时不自行填充；混合有/无时区不比较先后。RPT `time_stamp` 与 sensor 记录段起止的对应仅作描述。**相等或落在记录段内均不证明测试完成、全放电、容量已在截点前可得。** 无官方状态/生成脚本证明时结论为 uncertain，不生成完成 RPT mask。
4. 仅原主 Parquet，白名单为 `time_stamp, current (A), voltage (V), temp, source, rpt, step_no, total_dischg_thrgh_ah_rounded`。updated candidate 的文件身份及主文件对照被保留，但本 pilot 不读取 revised Parquet 的数值，不能声称已完成版本数值对齐。不得读取 `soc`、额外 population/median 列或未来计划来补充部署输入。
5. 从文件首记录流式读，不按完整寿命排序、取最大值、尾部值、长度或 row-group statistics。固定 batch 8192、最多 **1048576** 个返回 Arrow 行、物理累计 read 最多 512 MiB、最多 4096 个记录段。原草案 262144 行约 73 小时，因已知 1 秒采样及 C/3/运行小时尺度可能不足覆盖 50 单位，root 在任何真实数值读取前作本次唯一事前修正；run 后不扩大。另对累计已返回 Arrow payload 设 512 MiB 检查：超额批不进入统计，立即停止；SDK 只能在返回 batch 后检查此值，所以最多存在一个返回批的检测粒度，**不是对 codec 内部全部解码字节的硬保证**。物理 read 字节仍为 read 前检查的硬上限。
6. 首次达到 `provided total_dischg_thrgh_ah_rounded / published nominal_Ah >= 50` 即停止检查行。该坐标称**提供放电通量/静态名义容量坐标**，不称已认证论文 EFC。首值、原坐标和相对首 counter 的 offset 都登记，但 offset 不用于悄悄重定义 50 截点。counter 倒退/复位、负值或缺失/非有限即把该例记 uncertain 并停止，不拼接、清洗或自动换单位。首条已在 50 以上时同样记 uncertain，不能称已观察到跨越 50。仅字段名为单位提供候选，不凭数值量级就认证其物理单位；未能确认单位的来源限制保留给人工语义评审，不自动转换。预算前未到 50 保留并报告，不继续扩大读取。
7. 只描述已读前缀内 `(source,rpt,step_no)` 连续记录段及 RPT 时间关系。不会为每条未来 RPT 反向扫描全寿命找邻域。部分早期 RPT 邻域可在这同一前缀内覆盖；未覆盖不推断不存在。Arrow 返回触发点所在整 batch，Parquet footer/压缩 read-ahead 也可能触及后缀字节，codec/dictionary 内部解码量不可由该 API 精确观测；ledger 分开登记物理字节范围、Arrow 已返回行/payload 与实际检查行，不能声称完全没有后缀字节经过 I/O。

## 读取凭据与 suffix 检验

每例私有 JSON 包含 RPT 原白名单值、工作表行范围/XML 实际读取字节/首末解析时间、sensor 实际物理 read 范围、累计 read 字节、Arrow 返回行/payload、检查行数、检查时间范围、停止原因、记录段和容量/时间的不确定性。16 MiB 仅约束 worksheet XML，不声称约束 ZIP/共享字符串表/整工作簿全部 I/O。整文件哈希 I/O 与数值 reader I/O 分开；前者可读全部文件字节但不解析数值。RPT 与 sensor 失败都写当前 case 的 `.FAILED.json`，保留读取阶段、已捕获/解码行数或 sensor 行/字节范围；RPT 达行预算时额外记录触发行，不能把已见但未纳入 captured 的行隐去。不静默重试。

达到 50 或固定行上限后，仅在内存中对这次**已经读取的 source 前缀**复算 reducer：删除其后的 suffix，及追加被扰动的 suffix，比较结果完全一致。原数据不改。未达到截点/上限记 `NOT_TESTABLE`。这只验证本审计器在已消费前缀之后不取值，**不证明提供的累计列由因果前缀生成，不证明上游版本/容量标签前缀可用，不认证 RPT 完成时间**；不是严格预测输入合同的替代。

## 停止、交付与范围限制

本轮最多 1 次数值 pilot，`ATTEMPT.json` 在首次数值读取前创建；已有 attempt 即拒绝重跑。prepare/哈希失败不触发数值读取；新 schema/角色/身份/字节预算问题停止并保留真实完成数，不添加别名、不选替代电池、不改数据。不自动训练、拟合、下载、清洗、建立正式数据集或运行 inner/outer。

代码和人工测试先交 root 审核，**本文件创建时 prepare 和数值 pilot 均未执行**。root 审后依次执行 prepare、核验选择收据，再执行 run-pilot；真实完成状态只认 `SOURCE_PILOT_RESULT.json` 和私有逐例结果，不能用此计划代替。

优势：先固定有限 source 队列，把数值可用性与研究效果分开；直接保留两种容量字段及起止时间不确定性。风险：最多 10 例不代表全体；有界读取可能尚未到 50；累计字段上游生成、完整 RPT 温度/休息/截止、测试完成与容量发布时间、主/updated 数值差异仍需后续具体核验。未知未来完整工况计划是范围限制，不阻止 source 可用性审计或现有分布下的边际容量预测，但阻止声称给定未来计划的条件/反事实预测。

训练/优化器更新/拟合/scaler/模型样本均为 0。公开交付仅代码、协议、人工验收、脱敏计数和私有材料 SHA256；容量、sensor 值、日期时间、ID、权重和私有路径不公开。
