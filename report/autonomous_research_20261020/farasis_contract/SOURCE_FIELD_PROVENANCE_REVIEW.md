# Farasis 字段来源追溯：时间、容量与提供通量

核查日期：2026-10-21。**结论：现有官方资料没有认证三类字段的完整生成合同；本次 pilot 的停止标签不能解释为已经证明数据发生 counter 复位。** 本文只读文献、官方示例源码和既存 pilot 的 `prefix_summary`，不修改冻结脚本、不重跑 pilot、不解码任何新增 Parquet/RPT 行或寿命值。

## 已核来源与身份

|来源|可复核位置与身份|本次实际读取范围|
|---|---|---|
|作者正式发表页面|[Nature：Data availability / Code availability](https://www.nature.com/articles/s41586-025-09951-7)|数据指向 Zenodo，完整研究代码指向 Code Ocean；不能把其他团队的标准化预处理当成作者字段定义|
|作者数据 v1|[Zenodo 17654407，Files](https://zenodo.org/records/17654407)|公开目录列 `Parquet_analysis.py`，771 bytes，MD5 `786bd354f3e4e5da4a88f02dd5095dfc`；未下载数据包|
|作者数据 v2|[Zenodo 20564372，2026-06-06 / v2](https://zenodo.org/records/20564372)|公开目录为 `DATA.zip`，8.5 GB；未重新下载。已存 `FARASIS_LOCAL_REVISION/readme.txt` 的 2026-06-05 修订，SHA256 `85f7d6d896307d7f1118888be88c103f734b728b14645ca9e9632dad8ea3eb03`|
|官方示例|[`Parquet_analysis.py` 原公开文件](https://zenodo.org/records/17654407/files/Parquet_analysis.py?download=1)|只读本地文本 24 行，771 bytes，MD5 与官方目录一致；SHA256 `b5528ca27867dc9adfc0ae3604333c76dbdf4c0c6917a7af0979bf5599d75c7c`，未执行/import 示例|
|正式 SI|[Nature SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf)|本次在线核对印刷 p7–8、p23、p74，检索精确字段名与 throughput；原证据身份沿用 [STATIC_PROTOCOL_EVIDENCE.md](STATIC_PROTOCOL_EVIDENCE.md) 中的 SHA256 `430bba9558f3097492eda63f780c585a5f8a4f3392458813a31ebbf8e7e274c1`。没有把本地报告称为持久 PDF 缓存|
|作者完整代码入口|[Code Ocean DOI](https://doi.org/10.24433/CO.5569470.v1)，[capsule9957480/tree/v1](https://codeocean.com/capsule/9957480/tree/v1)|本次公开 capsule 请求返回 403，未获得源码；不能据不可访问推断代码没有某功能|

所有本地外部数据路径只使用别名。未检查任何 `efc life`、label JSON/NPY、逐电池寿命或新的电池数值。网络搜索出现的其他团队派生材料未用于认证原作者字段含义。

## 逐字段可写与不可写

|问题|直接证据|当前判定|
|---|---|---|
|RPT `time_stamp` 是测试开始、结束还是容量发布时刻？|v2 readme L12、L15–16：以 RPT 表为参照；容量和 DCR 可能共用重复编号；建议借时间戳定位通量位置，`step_no` 有时能辅助定位容量 RPT 结束|**未认证。** “用于定位”不能变成“就是结束/完成”。也没有一个已核的通用 step 编号或测试完成状态定义。不能按 timestamp 在截点前就认定容量可用|
|`discharge_cap` 与 `discharge_ah` 是否均为 Ah？|readme L1、L16 说明表中为放电容量并可计算容量保持率/SOH，但没有逐列数据字典或换算。SI p74 Table S1 的 nominal capacity 确为 Ah；SI p8 Eq17–19 的内部 `Q_discharge` 明确采用 As|**两个原字段的具体单位/换算与同义关系未认证。** 静态 nominal Ah 不等于工作簿字段已认证为 Ah；SI 内部 As 也不能反推工作簿必为 As。先保留原名和原值，量级比较只是兼容性线索|
|`total_dischg_thrgh_ah_rounded` 如何生成？|已核 readme、24 行示例和 SI 没有该字段的生成函数、积分公式、符号约定或 rounding 规则|**未认证全局累计、方向、单位、起点、重置和缺段政策。** 列名只能构成候选解释，不能单独作为单调累计认证|
|正常 RPT 通量是否计入原 EFC？|readme L13–14 描述一处已知拼接错序修订，要求在对应计算中调整一段 RPT 的通量归属；L3 另说明部分动态工况老化段未公开|**未认证全体正常 RPT 的统一计入/排除政策。** 特定修订不能推广为“所有 RPT 都排除/计入”，公开段不全时也不能宣称完整重算|
|另有字段能直接替代吗？|示例只读取 current、voltage、step、rpt、soc；没有生成 `net_thrgh_ah`、charge/discharge throughput 的代码或字段字典|**本次没有认证替代字段。** 不自动改读新列、取绝对值、累计差分或改用全序列最小值|

**置信度：**上述 readme/示例/SI 实际包含什么为高；“所有公开材料都不存在定义”没有证据，本文只说本次已核来源未找到；真实字段单位、方向与发布时刻继续为未认证。

## 示例与公式为什么不能补齐合同

官方 `Parquet_analysis.py` L9–15 只有整表读取与五个现有字段取出，L17–24 仅导出/绘图。它既没有提取容量、找测试结束的逻辑，也没有 current 积分、累计通量、EFC 或 round 的生成式。示例 L10 本身整表加载，不是严格前缀实现，不能原样执行来证明前缀可用。

[SI 印刷 p7，Eq12](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf#page=8) 的

\[
t_{\mathrm{typ}}=\left|\frac{3600 Q_{\mathrm{rated}}\,\mathrm{DoD}}{I}\right|
\]

是 SBI 观测时间的归一化尺度，不是数据列或 EFC 累积公式。[SI 印刷 p8，Eq17–19](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf#page=9) 中的放电容量单位是该物理方程内部的 As，仍缺少到两种工作簿字段的映射。

还有一条与严格截点直接相关的来源边界：[SI 印刷 p7，“Physics-based features obtained from SBI”段](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf#page=8) 明确说明 EFC50 的物理特征通常在其前后最近两次 RPT 特征间插值。**这是论文离线特征定义，不能直接宣称为严格 50 截点前可得输入。** 此判断不需要、也没有读取任何电池未来 RPT 值；不因此否定原论文在其原任务中的结果。

## 已有 pilot 停止究竟说明什么

本次仅复核已保存 10 个 source case 的 `prefix_summary`，未打开其 `RPT_rows`，没有新原始行读取。私有复核收据 SHA256：`3dfcebd1a5acf071dc8c56de6d464636ecced2c66e4840183f50a795fa705d1d`；逐例工件身份已由 [SOURCE_PILOT_RESULT.json](SOURCE_PILOT_RESULT.json) 保存。

- 10/10 的停止标签为 `UNCERTAIN_COUNTER_RESET_STOP_CASE`，都未到候选 50；这只是冻结审计器采用的保守停止规则。
- 在已读片段内，10/10 的首个 counter 为零，触发下降时 counter 首次变为负；缺失 counter 为 0 例，已读时间倒序和有/无时区不可比均为 0 例。这里只报告符号类别与匿名计数，不公开幅度、时间或电池身份。
- 冻结脚本 `scripts/audit_farasis_source_prefix_pilot.py` L378–390 先累计负值计数，再在 `q < previous_q` 时用上述标签停止。因此**从零到负的变化也会命中该标签，不能据标签直接宣布发生真实 counter 复位。** 带符号放电通量、计数器重置等解释目前尚未被来源证据区分。
- 数学上，单调累计值经过通常的确定性单调 round/floor/ceil 仍单调；“只是 rounding”本身不足解释下降。这里既未找到实际 rounding 算法，也未证明该列原本就应非负递增，不能用此逻辑替代字段认证。

这些记录不证明数据损坏、不证明全部通量字段不可用、不证明真实预测任务无法建立。它们只阻止把**当前未认证的非负递增候选解释**直接用于截点与未来坐标。未达到 50 的结果完整保留，不把未覆盖邻域说成已核验。

## 对继续研究的边界

可以继续独立的 source 坐标来源认证、已完成强 SOH/直接函数基线分析，以及与输入无关的目标/评分接口论证。只有后续具体证据才能支持选择某个带符号/积分坐标或测试完成规则；不从这次结果直接修冻脚本、换字段或自动补跑。

优势：官方身份、物理方程内部单位、序列字段单位与真实可用时刻被分别处理，且保留了 pilot 的具体失败边界。风险：Code Ocean 源码本次不可访问，最多 10 例且前缀早停；本报告不能关闭完整坐标合同。**严格前缀合同尚未认证，但这不等于全部研究必须等待或停止。** 未知完整未来工况计划仍只限制条件/反事实主张，不阻止 source 可用性审计或既有分布下的边际容量预测。

本次新增训练、拟合、scaler、模型样本、原始数据修改与 pilot 重跑均为 0；使用 PDF 技能仅核对公开 SI 文本/公式。
