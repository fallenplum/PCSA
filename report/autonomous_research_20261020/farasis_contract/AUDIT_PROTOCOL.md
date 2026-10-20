# Farasis 观测合同：元数据阶段审计协议

事前草稿：2026-10-20；审阅修订：2026-10-21，`FARASIS_OBSERVATION_CONTRACT_SCHEMA_V1`。截至本次人工验收，尚未运行真实审计。本协议与正在运行的 C-v1 强容量历史基线资格试验使用独立命名空间，不修改其代码、执行锁、队列或结论。分区seed保留草稿登记值，不因跨日改变。

## 1. 本阶段的唯一产物

只建立数据可用性、文件身份、schema、访问分区与尚缺信息清单。**不训练、不清洗、不生成模型输入、不提取新电池的容量/温度/电流/寿命数据行，不下载数据。** 本阶段不能宣布新任务的数据合同或预测机制已经成立。

源根别名为 `FARASIS_LOCAL_REVISION`：本地 `dataset/DATA` 的现有文件；对照别名 `FARASIS_ZENODO_V1_SMALL`：既有官方v1的三个小文件。真实目录、cell/group ID、文件对应表、文件名与版本个例只进私有 `.cache/autonomous_research_20261020/farasis_contract/`。公开仅统计、schema说明、受控状态和私有清单哈希。

`scripts/audit_farasis_observation_contract.py` 不导入 NumPy、PyTorch 或模型模块；不存在数值读取或训练入口。`require_numeric_access` 对 source 与 sealed 都失败；本阶段没有允许数值读取的命令行开关。

## 2. 先核版本与组表，失败即停止

官方来源：[Zenodo v1](https://zenodo.org/records/17654407)、[官方readme](https://zenodo.org/records/17654407/files/readme.txt?download=1)。123个电池、37个近似同条件组、8个电池类型是官方描述，仍须与实际元数据逐项一致。

首先核验以下小文件身份。任何缺失或哈希变化都不得自行改用另一版：

| 工件 | 固定 SHA256 |
|---|---|
| 官方v1与本地共同映射表 | `3274c77e71ef5dd42436e9d09ac08108154b3b87ace6059b7ff985f320cb3086` |
| 官方v1 readme | `b515699ac44e3b5bc81b9b60a6b78ed4b2afc8811f5a1dc4f2a7362097867ef7` |
| 官方v1 RPT zip | `fe688b126846715f493a8141b19c233487754bbcc3836270e566076be1842f3f` |
| 本地修订 readme | `85f7d6d896307d7f1118888be88c103f734b728b14645ca9e9632dad8ea3eb03` |
| 本地修订 RPT zip | `6999fb8dbb08d16fa1503fce0fad7381bf17b9a0d04d08ece7ff1820e7e670a5` |

只按 workbook 顺序的第一个 sheet，严格要求首行存在唯一的 `cell index`、`group index`、`Cell Type` 三列；大小写和首尾/重复空白作字面标准化，不模糊匹配字段。数据行只保留这三列。`efc life` 和所有未白名单列的单元格值不收集、不转数值、不保存、不用于选择；不接受白名单列中的公式作为类别身份。

实现使用流式 SAX：忽略列的字符回调不存内容，共享字符串表只取白名单单元格引用的索引。ZIP/XML的序列化字节仍可能经过I/O和XML分词，**这不是没有读取文件未来字节的声明**，而是非白名单值不进入审计计算的边界。原文件只读，不重写、删除或修复。

核验唯一123电池、37组和完整的记录 Cell Type。重复/缺失 cell、缺失类别或组表版本不明时输出 `BLOCKED_METADATA_CONTRACT`，不自行修组、填类别、看寿命或按结果挑子集。

官方v1 readme第5行说同组电池属于相同type、在近似相同条件循环，但这没有单独证明映射表的 `Cell Type` 与制造批次标签、文件夹层级严格等价。观察到的类型数与论文8类型不同、组内出现多个记录类型、目录与类型不完全同名时，记录为需要澄清的元数据问题，不把合法跨batch组先判为数据损坏，不改组或重抽。组不是37个独立新域。

## 3. 确定性访问分区

组表核验后，在读取任何新电池数值、覆盖率或寿命前形成私有**审计访问分区**：

1. 组 ID 只允许规范化的非负整数类别标识（允许零起始编号），保留全部123电池。
2. 对每个组计算 `SHA256("PCSA_FARASIS_OBSERVATION_AUDIT_V1_20261020|group=" + canonical_group_id)`。
3. 按摘要升序、组 ID 字面平局规则排序，前30组为 audit-source，剩余7组为 sealed；同一组全部电池角色相同。
4. 不按容量、寿命、曲线形状、未来有效长度、文件覆盖情况、类型平衡或预计模型性能重新抽取。

该分区只控制以后可能开展的数值审计访问；本阶段两侧均只做身份/schema。它不是已经实施的模型训练/最终测试划分，不能抹去历史阅读和开发曝光，也不预承诺 sealed 部分构成独立外部泛化证明。真实角色/ID清单私有、公开只报组数/电池数/类型计数和私有清单哈希。

## 4. 文件身份与 schema：两侧同样只读元数据

不按名称模糊匹配：文件 basename 的首段十进制 cell 标识必须精确对应白名单映射表。每电池恰好一个普通 Parquet 和一个 RPT workbook，允许零或一个更新候选；身份歧义、缺文件或路径逃逸即停止，不按可用性重选组。记录目录与映射 Cell Type 的字面对应是否一致；它可能表示更细批次，不以单纯目录不同名判错或重定义类型。

对文件可流式读取不透明字节计算完整 SHA256，不解码观测列。大型文件哈希会经过未来序列化字节，不作为模型输入。Parquet只请求 footer 的字段名/类型；审计代码不请求、检查或输出 row-group统计、数值列、首尾观测或行数。底层库可以加载包含这些信息的完整footer，不宣称未接触其序列化字节。RPT workbook只读取第一行表头，不读取 capacity/DCR/time 数据行。

关键 schema 包括 Parquet的 `rpt/source/step_no/time_stamp/current (A)/voltage (V)`。RPT workbook仅登记本次元数据检查已观察到的两种编号字段 `RPT Number` / `rpt`，和两种容量候选原名 `discharge_cap` / `discharge_ah`，另要求唯一 `time_stamp`。每表编号和容量候选都必须恰好一种；两种同时出现或同名重复都拒绝擅选。不把两种容量字段做数值转换或宣布其单位/测试语义相同，私有清单保留原名和字段级schema分布。字段存在不是测量语义或数值可用性认证。

2026-10-21，root批准后的123份纯表头检查确认：编号字段120份为 `RPT Number`、3份为 `rpt`；容量候选42份为 `discharge_cap`、81份为 `discharge_ah`。没有读取任何数据行或寿命值。编号只做这两个明确名字的登记，容量只保留这两个候选原名，不自动扩展其它字段。`is_outlier`、`s`、temperature/current/median等额外字段仍仅是schema；不作前缀可用mask、不按其删电池/标签、不推断未来条件可得性。将来如需使用，必须另核其生成来源和严格cutoff边界。

官方说明7个MP/driving电池的aging段因专有信息被删，本阶段只按路径中的独立 `MP`/`Driving` 标记报告候选覆盖数。不得把 Parquet存在等同具备完整aging RAW。若名称元数据不能确认7个身份，保留阻断，不看数值找足7个、不暗删样本。

## 5. 必须保留、不能在 schema 阶段补猜的问题

| 问题 | schema阶段允许确认 | 下一数值阶段前仍需的合同 |
|---|---|---|
| 37组与类型/批次 | 原组表 cell/group/type 三列及组内一致性 | 组的实验条件定义、类型与制造批次关系；不能用group ID伪造温度/倍率 |
| RPT17修订 | 固定修订readme、更新候选的身份/字段；个例ID私有 | 与RPT容量时间对齐的确定版本、throughput重排规则；本阶段不应用修订、不排序数据 |
| Capacity与DCR | 表头同时包含相关字段、原readme说明重复RPT | 区分两个事件，按来源、时间戳/step配对；不能把所有非空rpt片段当capacity测试 |
| 两种容量字段 | 逐表保留 `discharge_cap` / `discharge_ah` 原名与分布，不读值 | 在固定source数值合同中核单位、符号、测试状态及其是否可比较，不因名字相近自动统一 |
| 严格cutoff | 明确数值接口不存在、先按metadata定访问角色 | 完全独立前缀对象；只用截止前完成的RPT/aging；改删后缀输入不变的真实检查 |
| Nominal容量 | [静态协议证据](STATIC_PROTOCOL_EVIDENCE.md)核验Nature正式SI印刷p74 Table S1（PDF物理p75）：PA-b1/b2/b3为73Ah，PB-b1/b2、PC-b1/b2为76Ah，PD为84Ah | 将实际记录的Cell Type与已公开静态值严格对应并核单位；禁止用全寿命最大容量/未来RPT补分母。这些设计值不认证全部RPT温度/倍率 |
| C/3与完整放电 | 静态协议证据已核SI印刷p23 Fig S4及作者方法：周期插入C/3恒流放电用于容量标定 | 对实际源事件核对，保留温度、静置、截止/SOC范围未认证边界；不能只由rpt列名认证全部低率完整放电条件 |
| 真实EFC | 存在Ah-throughput相关列的schema | 定义累计绝对电量、参考Ah分母、RPT电量计入与重置/错序；不得用efc life构造输入尺度 |
| 未来h | 可事先规定按请求的记录/时间/暴露坐标研究 | 未来工况是否真正预先给定；真实未来RPT时间/EFC不能默认为预测时已知，不以真实寿命归一化 |

不确定的未来运行计划必须保留为未知。近似组的运行条件人口平均、未来Parquet统计和文件名分类不能代替预测时可见的完整计划。**未知完整计划不阻止source数值数据可用性检查，也不阻止现有观测分布下的边际容量预测；它限制的是给定计划的条件预测或物理反事实主张。**

静态nominal参考证据源PDF SHA256为 `430bba9558f3097492eda63f780c585a5f8a4f3392458813a31ebbf8e7e274c1`，来源、表号、类型对应和温度/倍率边界由 `STATIC_PROTOCOL_EVIDENCE.md` 固化。该文档固定SHA256为 `96a517dcfbce7f0d15bb61f86daacf33190391c9e90713d1d1d4fcb093e45645`；审计器先核该证据身份并在收据中绑定，不将其称为审计器已独立验证全部实测条件。

## 6. 输出、停止与验收

本阶段唯一可执行命令为 `python scripts/audit_farasis_observation_contract.py --run-schema-audit`，**须root审核本协议和人工验收后才运行**。本次实现交付不会自动执行。输出为私有 `PRIVATE_AUDIT_MANIFEST.json` 和公开 `SCHEMA_AUDIT.json`；现存私有清单不得覆盖。

第一次执行在第20份RPT表头处因原程序只接受 `RPT Number` 而停止，此前已读取全文件身份的不透明hash；没有观测数据行、寿命值或optimizer更新。它是实现兼容假设失败，不认定数据坏。原脚本/协议、失败日志和JSON保留私有原字节，公开 `SCHEMA_ATTEMPTS.json` 绑定原身份与失败event哈希。后续123表头检查也是纯元数据诊断，不计为完整重跑。

修复后最多由root审阅再手动启动一次完整attempt2。CLI启动前核对ledger中登记的新script/protocol身份并登记RUNNING，完成或失败后保留状态和结果hash；已经开始attempt2则拒绝自动再跑。原 `SCHEMA_AUDIT.json` 可以写入attempt2结果，attempt1负记录继续留在ledger。新字段问题再次出现即停止，不能自动扩展别名、改分区或反复执行寻找通过。

如果组表身份/登记小文件版本失败，立即 `BLOCKED_METADATA_CONTRACT`。元数据完整后报告 `SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED`，不声称已经开始下一步。

原始大包对应、静态nominal类型匹配、capacity/DCR时间配对、标准RPT条件和cutoff/EFC是**下一次固定audit-source数值可用性审计要检查的问题**，不是要求审计开始前已经全知的循环门槛。未知未来计划写入 `scope_limitations`，不列硬阻断。本脚本始终0观测数值；只有另行审核的下一阶段实现才能对固定audit-source检查这些问题，sealed组继续拒绝数值读取，不提供通用解封开关。

人工验收只使用合成小XLSX/文件与metadata：验证efc-life投毒/改变不影响允许三列或访问分区、共享字符串白名单、公式/版本/重复身份失败、组内类型/目录层级差别如实保留而不自动改组、分区与行顺序无关、精确文件对应、只读Parquet schema API、source/sealed数值入口均失败、无原数据写入和匿名公开字段。新增明确编号/容量字段及双列歧义、未知字段拒绝、attempt2身份/次数限制和负记录保持测试。人工验收不调用optimizer、模型或真实数据审计。

优势：先封闭身份、访问边界和可反驳的测量语义问题，避免根据新电池结果重新选组或混用版本。风险：元数据阶段不能证明数据质量、可用RPT数量、前缀够用、物理因果或模型增益；不能将“schema通过”写成这些结论。
