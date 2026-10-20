# Kim 动态操作数据：有限 metadata 资格核验

2026-10-21。**结论：可进入“同信息、已知类别计划”的 source 基线合同制定；当前不启动拟合，也未证明模型增益或研究新颖性。** 与此前 iMOE 归档的 loader 路径缺失不同，本地 Kim 原始包在目录层面具备作者声明的 72 aging＋8 highly-dynamic 文件结构，另有对应官方加工/分析源码。还需明确计划类别映射和预测起点可得时钟，而不是继续补更大网络。

## 本次读取的实际边界

本地包用别名 `KIM_DYNAMIC_OPERATIONS_V2/source.zip`。先读取 ZIP 中央目录和既有官方源码/manifest，再保存私有 `metadata_qualification_20261021/PRIVATE_SCOPE.json`，最后一次读取按原始路径字典序事前选定的 4 个 aging source CSV 首行。每文件上限 16 KiB；实际每个 217 B、合计 **868 B**，四表头相同。没有请求、返回、解析或保存第二行；8 个作者 highly-dynamic 场景成员未打开。ZIP 解压流可能内部缓冲超过首行的字节，此处 868 B 指返回的首行字节，不冒充压缩流物理读取量或 codec 内部解码总量。

另按 root 明确授权，对原 ZIP 做一次不透明字节顺序读取，同时计算 SHA256/MD5；未解压其中数据。没有运行 `testzip`、重算全部成员 CRC、读取任何电池记录值/MAT/NPY/权重或模型结果，没有 scaler、清洗、训练、forward、Git 操作。notebook 仅读并提取 JSON 的 `source` 字符串数组，未解码 `outputs` 或运行代码。

一次目录诊断最初误用加工文件的 `_b` 命名正则检查原始文件，因格式不符停止，发生在 scope 和 header 读取之前、CSV 打开 0。根据已观察的原始目录格式修正仅 metadata 检查，事件单独保留；没有因此重选电池或读数。header 阶段仅一次执行。

## 文件结构与身份

[作者 Mendeley Data v2](https://data.mendeley.com/datasets/h2y7mj4kt7/2) 的说明发布于 2024-10-14：80 块商业电池，其中 72 块为 24 种操作顺序各 3 次电池重复，另 8 块具有更频繁变化的操作；aging 为 4 段各 150 cycle，highly-dynamic 每 25 cycle 改变操作。该页给出标称容量 3.5 Ah、控温 25℃。这些是作者元数据，非本次从记录值复算。[官方说明](https://data.mendeley.com/datasets/h2y7mj4kt7/2)

|本次直接核到的目录 metadata|结果及限制|
|---|---|
|原始 ZIP|674,610,935 B；80 个 CSV，无 MAT/NPY 成员。目录压缩前大小合计 3,478,018,758 B；未全解压。|
|`Path-dependent degradation dataset/Raw data`|72 个文件；文件名具有 24 种 L/M/F/H 四符号全排列，每种恰有 3 个重复槽。符号的电流/DoD 等物理含义未由本次文件名检查认证。|
|`Highly dynamic operation dataset/Raw data`|8 个文件，维持作者场景角色；仅查看文件名/目录 metadata，没有首行或数值读取。|
|目录完整性层次|成员路径无重复、无加密；80 个 `(CRC32, uncompressed_size)` 元数据对均不同。CRC 来自中央目录，不是本次按完整内容重算。|
|跨两类目录的身份风险|有 3 个相同 basename，但对应 CRC/size 不同。必须保留 dataset family＋完整相对路径为身份，不能按 basename 合并成同一电池。作者说明为两个数据集共 80 块；本次未用仪器通道/序列号独立认证硬件身份。|
|既有官方加工包|manifest 列出 aging 的 72 个 diagnosis 文件、dynamic 的 8 个 diagnosis 文件及各自容量/计划表；本次未读这些 CSV 或 Excel 数值。|

原始 aging 文件经作者加工代码的 `file[:2] + '_b' + file[-5]` 命名规则，与缓存 manifest 的 72 个加工 diagnosis 路径构成一一对应，排序也与 24 组×3 的分析代码一致。这个结论只用目录/字符串，不使用电池未来容量。作者代码把重复槽写作 `batch`；**不能据这个变量名声称已认证三个独立生产批次**。

没有找到与原始大 ZIP 相邻或既有 Kim 文献缓存中的旧下载收据。当前一次不透明字节身份为 SHA256 `8477c38e1c54feb15473d31da34bb997a7a3c87436902dd73132b2414607710c`，MD5 `6f28b4bb18de5f002889699c930d6680`。现存 size/mtime/目录和该新收据均保留。**这建立当前本地字节身份，不是官方 whole-ZIP checksum 比对成功或下载来源真实性认证。** 官方渲染页本轮未提供可比的完整 ZIP checksum。

## 四个 source 表头能支持的接口

四个首行均有 19 列：`DataSequence`、`Channel`、`StepNo`、`Type`、`StepTime(H:M:S)`、`TotTime(H:M:S)`、`Voltage(V)`、`Current(A)`、`Capacity(Ah)`、`Power(W)`、`wattHour(Wh)`、`CurCycle`、`TotCycle`、`Avg. Crt`、`Avg. Vtg`、`Capa. Sum(Ah)`、`Char. Cap.(Ah)`、`Dischar. Cap.(Ah)`、`Unnamed: 20`。

这证明有限 source 样本的字段接口含步骤、阶段、时间、循环、实测电压电流与容量字段及标注单位；没有验证字段值、计时是否重置、cycle 与实际老化循环的换算或每个 RPT 的有效支持。四表头没有独立温度/setpoint 列，不能把实测 `Current(A)` 当作免费未来指令，也不能据 4 个首行推广所有 80 表的 schema 已验证。

## 官方代码将状态、计划与目标如何分开

原官方代码来自 [Zenodo v1.0.0 / 13932444](https://zenodo.org/records/13932444)，归档根以 `c0f067b` 结尾；[README 对应源](https://github.com/psalmschoi/Degradation-path-prediction-under-dynamic-operations/tree/v1.0.0) 指向上述 Mendeley v2。以下为静态实现，不是运行复现。notebook 引用原 cell 编号；私有 source-only 文本保留逐行定位。

|作者路径 / 缓存别名|实现证据|对新合同的含义|
|---|---|---|
|Path-dependent `Data processing.ipynb`，099，cell 2|在 `TotCycle=4,34,…,724` 的 discharge 记录取末个 `Dischar. Cap.(Ah)`，输出标为 0,25,…,600 的容量表。|给出了直接容量标签抽取候选，不需要先预测 DI 再映射容量；但实际完整放电支持、RPT 完成时钟和坐标映射仍未从原始行核验。|
|同文件 cell 3|在 `TotCycle=2,32,…,722` 的特定 rest/StepNo 块计算末端电压减第二条电压，得到 10 个诊断量；根据顺序阶段选择 step 映射。|诊断量需要相应 rest 块完成；不能在块开始时使用其末值。容量与诊断发生在不同原始循环，不能把诊断 cycle 起点自动当作含后续容量的预测 cutoff。|
|Path-dependent `Data analysis/functions.py`，096:75–90|把当前容量与 10 个 DI 拼为 11 维状态，容量用固定 3.2 除。|这是作者的诊断状态输入，不是单纯 SOH 历史。官方标称 3.5 Ah，代码 3.2 是除数而非本次认证的 nominal 或健康真值；不能沿用该除数便自动称认证 SOH。|
|Path-dependent `Data analysis.ipynb`，021 cell 4|未来 `sequence` 从独立 `sequence list_index.xlsx` 读取，类别数为 4；与当前诊断状态分别输入。|未来条件接口是计划类别序列，**不是代码从未来实测 I/T 计算条件的路径**。但 Excel 的类别→L/M/F/H→物理指令映射和顺序展开尚未读值或核来源，当前仅认证该独立输入接口。|
|096:116–145|类别 embedding 进入单向 GRU；初始 hidden 来自当前状态。|固定同一状态和已共享的计划前缀时，较晚条件没有计算路径改写较早输出；该非预知结构在 Kim 已存在。单独提出“计划前缀一致”不能作为超越该工作的机制创新。此次未执行前向数值验证。|
|096:224–244|状态取 t，计划取 t:t+n，未来 DI 目标取 t+1:t+n+1。|有明确的起点与未来切片接口；多起点窗口仍属于原电池，不能将其当独立重复。|
|Highly-dynamic `Data analysis.ipynb`，004 cell 4；`functions.py`，015|读独立场景计划/状态与已训练模型进行预测。|维持这 8 个场景的作者测试角色。模型文件本轮没有载入，未进行场景预测或窥看标签。|

README 还说明原始数据仅保留 4 位小数，而另外提供 6 位预处理数据。若以后重建，必须事前选定“源前缀重建”或“既有精度产品”口径，不能混用后称精确复现。本次不重建或比较两套数值。

## 划分能识别哪一种泛化

021 cell 4/5 显式设置 `groups=np.repeat(np.arange(24),3)`；096:20–55 实现组划分，196–244 **先按这 24 组划分电池，再构造多起点窗口**。目录与命名一一对应支持将该组解释为 24 个完整顺序及其 3 次电池重复，而非将 72 个窗口随机混分。由此具备制定完整顺序组留出合同的工程基础，优于只有无来源文件列表的情况。

仍须限定三件事：一是完整顺序留出不保证每个起点的“未来后缀/局部组合”也未在训练出现，部分历史与后缀可重合；二是相同类别历史或当前容量不等于同一真实潜态，不能称观测了同一电池的反事实计划；三是 096:256–279 用同一 val 的指标选 epoch，作者这些开发 fold 不能直接改称本项目独立新测试。所有新角色和组合定义必须在看标签/误差前固定，保留既有文献与数据暴露说明。

## 资格决定、优势与风险

**GO：制定一个 source-only、同信息的强基线合同。** 现有完整目录、原始字段、官方事件选择代码、独立类别计划接口和顺序重复分组已经构成具体入口；不需要因为无法在 metadata 阶段证实全部计时细节而停止所有推进。该 GO 不授权本报告自动训练、打开作者 8 个测试场景值或开启全数据清洗。

最低比较边界是给所有候选相同的当前容量、已可得过去观测及相同未来计划类别；区分观测历史直接函数外推、共享预测器残差及诊断 RAW/DI 条件增量。若新模型给 DI 或未来计划，强基线也必须得到同样信息；不能用仅容量模型的弱对照来证明新增结构有效。此处仅列资格边界，不生成新模型组或预算。

下一份合同需要有限补足的材料是：source 计划表的类别映射/阶段展开及其指令来源；容量与 DI 事件的前缀可得时钟和固定坐标；完整顺序留出与未来局部组合重合的区别；当前产品身份与官方文件 metadata 的绑定。未知部分不凭容量、误差或模型表现补齐，也不把新 split 称作抹去此前开发暴露。

**优势：**真实 24 顺序×3 重复的文件支持、清晰的类别条件接口与可追溯源码，可以直接检验强基线是否已解释已知计划下的收益。**劣势/风险：**缺旧下载校验收据；payload 完整 CRC/数值支持未验；计划类别尚未展开认证；输入可得时钟待固定；单向条件 GRU 已是前作，宽泛“顺序建模/前缀一致性”缺新颖性。

置信度：高——目录/首行/代码接口和命名对应的当前事实；中——足以进入受限 source 合同制定；未认证——完整前缀样本支持、严格未见局部组合、因果健康识别、预测效果和论文级创新。此轮真实拟合数为 **0**。

## 可复查身份

私有 namespace：`.cache/autonomous_research_20261020/literature/kim2025/metadata_qualification_20261021`。Scope SHA256 `6935282e6b458cd867e799055d27f9b9e254c3fae63992ec88c519b3ffeadd1d`；目录收据 `c1f0e35d3f4154e78f741ed5281f5b56cf5954667d2de4bd8a47ae4bd9995dc2`；当前字节身份收据 `62030ba68ea6ec8538fa42251f693a58658f6ed16d689ba4e7048d9707e316b1`；4-header 收据 `e0937b89ff0593d18bfaf6ee26b374c3de83860a427127efe1c5cf2746a71d67`；metadata 初次格式检查事件 `ce6043736796ceb453b9ae89640ac6e61a83b37b7544dfef7cbd893de22cfe8f`。

官方代码 manifest SHA256 `6633d94831aa71ffebebac6b2d03b83d4a8970381ef70e8053e922589d7ec818`；此次读取的 7 份 py/md/notebook 源文件哈希均与其 manifest 一致。096（aging functions）`02988cea425be97987c0cfc3e9d04cbe06ece6db446ca4ba6b33e4c9cba53a9c`；099（aging processing）`4e58b0f9ca998be9b0b035308439476f321c87d585c0c0feb31f172539afe5b6`；021（aging analysis）`94c00d3ed1e25133dd5016accc123d68966537631c13dafe15ebf2f33fd6557d`。这些源码身份不替代原始大 ZIP 的官方 provenance 核验或一次实际运行验收。
