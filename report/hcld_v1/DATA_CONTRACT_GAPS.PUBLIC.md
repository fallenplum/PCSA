<!-- Anonymous publication projection; original SHA256: 5efc44006cc9614813036b8f49cec2795c7d0108a508f65bda03764fd982049d; original retained locally, not modified. -->
# HCLD C 数据准备：已定位输入与最小缺口

实际检查日期：2026-10-18（Asia/Shanghai）。父提交为 `4693f62003df1e5febeaa036e16e584580de3ae0`。本次数据子任务读取源码、执行锁、文件名／长度信息，并只打开1个已固定 source-train PKL 检查前100条结构。**整体 pickle 必然反序列化 source 的未来记录字节；载入后立刻只复制前100条并丢弃全对象，未检查或处理未来观测值。旧 NPZ 解码、inner/outer PKL 读取、C 数据物化、训练均为 0**。

## 1. 当前可以确认的事实

原始提供记录位于 `[LOCAL_ROOT]/<domain>/*.pkl`。这里的“原始”指 BatteryLife 提供的统一记录对象，不能冒称未经任何处理的实验设备日志。

由 `configs/N46_E02_EXECUTION_LOCK.json` 的精确 basename 身份列表进行匹配，无需打开旧缓存。四任务三角色的全部文件均有唯一精确匹配，合并为 576 个物理电池文件；文件存在不等于已通过数据合同，更不等于 C 最终 cohort 仍有 576 条。

| 固定任务 | source-train 文件 | source-val 文件 | inner 文件 |
|---|---:|---:|---:|
| outer HUST / inner ISU_ILCC | 352/352 | 38/38 | 142/142 |
| outer ISU_ILCC / inner MATR | 299/299 | 32/32 | 103/103 |
| outer RWTH / inner Stanford_2 | 386/386 | 41/41 | 101/101 |
| outer MATR / inner Tongji | 365/365 | 39/39 | 69/69 |

本次没有使用任何命名模糊匹配，Tongji 也全部精确匹配；utility 中显式的 `--`／`-#` 兼容分支未被真实名单触发。每个任务角色内部不重叠；同一电池跨任务重复出现不能增加独立样本数。

上游当前代码说明统一对象含 `cycle_data` 列表，每条记录有 `cycle_number`、`time_in_s`、`voltage_in_V`、`current_in_A`、充／放电 Ah 容量，以及电池级 `nominal_capacity_in_Ah`、`SOC_interval`。

已固定 `outer_HUST__inner_ISU_ILCC/source-train/[ANONYMIZED_SOURCE_CELL]` 做单例结构核验，文件 SHA 为 `c5bb8c6bebf8595823c6fee191b8ca8dda64e2812b101780cc8eb78286364799`，12,143,404 bytes。复制的前100条保有这些字段，首条5个数值数组均长512且全有限，提供额定容量为1.1Ah、SOC区间 `[0,1]`；100条未修复观测 SOH 均有有限正容量来源。前缀抽取 primitive 对“完整对象先截断”和“预截断对象”完全一致；这**不是**尚未实现的 C 重采样／清洗全路径的因果性认证，更不代表全部576条字段实际完整率与数值范围已经验证。未查看全序列长度、EOL、后缀容量或其他未来观测。

原 SOH 生成器在主工作区 `third_party/BatteryMFormer/process_scripts/generate_soh.py`，其观测量公式为 `max(Qd_Ah)/(nominal_Ah*DoD)`，带 RWTH 1.85Ah 特例，同时还含末端健康筛选、按阈值截断、尾部外推。HCLD C 不应直接调用该管线生成部署输入。

BatteryLife 自身的统一记录也已包含处理：例如 HUST 可去掉开头问题记录；RWTH 可按容量删除异常记录；Tongji 可按逐记录容量条件删记录；time normalization 可转换单位、压缩时间间隔。因此本轮任务必须保留“观测序号／提供 cycle_number／提供 start seconds”三列，不把记录序号自动翻译成连续物理循环或真实日历时间。源代码当前身份记录在 `DATA_READINESS.PUBLIC.json`，没有回放原实验日志。

## 2. 尚缺 01 合同造成的具体阻塞

根目录新 `CODEX_TASK.md`、02、03、04 可以确定模型接口和推进范围，但不能唯一确定以下数据科学规则。目前缺失 01 最小数据合同，故没有自行选择一个最容易训练的版本：

| 需要 01 决定的项目 | 当前不能自行补出的选择 | 完成前允许做的工作 |
|---|---|---|
| SOH 输入 | 不修复／仅前缀内修复、异常或缺失 SOH100 的处理、是否及如何保留缺记录 | 从给定前缀计算未修复观测诊断及 valid；不生成训练 S |
| 容量和 DoD | RWTH 特例是否沿用、无效／缺失 SOC 的处理、是否接受超范围观测 | 读取明确静态元数据；无效值报错，不按首圈或全生命周期估计替代 |
| phase 分段 | 显式 A 阈值、休息与 CV、多个符号片段合并还是选片段、Q 的阶段来源 | 保留电流符号候选索引；不冒称完成 phase 认证 |
| 每阶段 150 点 | 固定时间／容量／提供记录序号坐标、重复值和间断段规则、何处允许插值 | 保留原 FP32 数组与每通道有限测量点 mask；不凭旧 float16 升精度 |
| RAW 有效性与 coverage | 逐点 mask 如何传播至插值点、min-support 阈值、缺 phase 表示 | 不把数值填0变为观测；不构造全常数 quality 冒充有效变化 |
| 未来监督 | 只用提供观测还是允许 cleaned 点、支持上界、阈值／截断／删失语义 | 保持未来加载接口封存；不使用旧 processed 序列作 C 标签 |
| 统一 cohort | 确切纳入规则、不可用记录是否允许补齐、所有模型同一支持矩阵 | 可以核查文件可用性，不能据末端或模型表现筛样本 |
| 编码与 source 统计 | encoded SOH 映射、保留哪些幅值单位、统计分母和掩码保护 | 对底层函数显式维持 A/V/Ah/秒单位；不拟合新 scaler |

这不是要求先完整回放历史所有缓存，也不是旧 review 的永久禁止令。最小解决方法是提供本轮 01 和完整包，以该合同创建新的输入／目标版本，保留旧 canonical 不动。RAW probe 的输赢也不是 C 或新网络的开训门槛。

## 3. 已实现的独立底层 API

`scripts/hcld_data.py` 只提供可审计构件，尚未提供完整 C dataset：

- `extract_prefix_records(raw, k=100)`：首先切 `cycle_data[:k]`，随后只复制允许的记录字段与静态容量元数据；输出不含 EOL、域、材料、温度、全序列长度或 processed SOH。
- `numeric_record(record)`：FP32 保存单位和每通道 finite mask；无效值在任何数值算术前变为0，mask 保持 false；缺字段或数组长度冲突报错。
- `nominal_capacity_and_dod(prefix)`、`observed_prefix_soh(prefix)`：只计算明确给定前缀的未修复观测诊断，不做异常恢复、双侧插值、尾部外推或 cohort 决策。
- `record_coordinates(prefix)`：分别保留观测序号、提供的 cycle_number、提供秒数。未知值是 missing，不能当0时间。
- `phase_sign_candidates(record, current_epsilon_a=显式值)`：只提供正负电流候选，不私自决定复杂分段／150点重采样。
- `RoleRegistry.from_file(...)`、`assert_access(...)`：读取固定任务身份、检查各角色不交叉。prefix 访问可以按注册身份区分，future utility 只开放 source train/val；没有 outer/test，也没有通用 inner 解封按钮。
- `index_supplied_pkls(...)`、`resolve_registered_path(...)`：只按文件名核查可用性，不反序列化。

本机运行 `D:/Anaconda/envs/tslib/python.exe -m pytest -q tests/test_hcld_data.py`：**22 passed**。这些是本轮自己实现的合成底层测试，覆盖后缀扰动／毒化、深复制、容量与单位、非有限 mask、编号、phase 符号、角色封存、身份歧义与缺包失败。它们不等于原包 TEST_MATRIX，不等于真实数据端到端前缀因果检查。

## 4. 下一步最小执行范围

收到 01 和完整登记包后，先在当前固定 source-train 身份及另一事先固定样本完成完整 C 路径检查。若使用整体 pickle，明确记录“反序列化读取了未来记录字节”；立即截断成只含前缀的独立对象，再进行全部输入处理。后缀扰动、删除后缀、完整对象先切再处理与预截对象处理应数值一致；不能声称操作系统没有读过原文件后缀。

随后按同一冻结规则核查全部拟纳入身份，生成新的 C point-provenance、cohort 差异及仅 source-train scaler。source-only labels 可合法用于训练，但部署 forward 只接收本人的前缀；inner future 仍须等 56 个单元 source 选择统一封存后才开启。新的数据版本必须重训全部七组，旧 N46/SMHT SOH 分数只做标注参考，不并入主表。

**优势：** 全部旧角色的原提供文件已定位，纯 prefix-first 构件及合成信息边界可独立复用。

**劣势／风险：** 数据科学合同仍缺项；真实有效性仅有1个 source-train 结构单例，可支持 future 长度、最终 cohort、quality 分布与完整 C 端到端后缀不变性尚未实测。

置信度：文件身份匹配、当前源码规则和22项合成测试为高；真实 C cohort 和实际数据合法性目前未知。
