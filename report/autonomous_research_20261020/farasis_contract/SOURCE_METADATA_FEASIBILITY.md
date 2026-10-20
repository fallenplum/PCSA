# 容量字段合同的元数据可行性

日期：2026-10-21。**source 中 `discharge_cap` 为 18 组/32 电池，`discharge_ah` 为 12 组/54 电池；现有可访问官方材料仍未给出从重复表行中选择标准 C/3 全放电容量的明确规则。** 这些元数据只说明独立任务可能覆盖谁，不能认证字段含义、挑选表行或代替真实预测实验。

## 输入身份与本次边界

只读 schema 阶段既有 `PRIVATE_AUDIT_MANIFEST.json` 与公开 `SCHEMA_AUDIT.json` 的角色、Cell Type、group/cell 元数据和容量字段原名。未打开任何新增 RPT/sensor/Arrow 行、sealed 数值或寿命标签，不改变原十例、划分、旧报告或 reader。

- manifest SHA256：`07c9487ead8632352a71e3e64bee5bc6a086364d9a9675edea57e6e46ad5e151`。
- schema 收据 SHA256：`0a4cf7786641bd119abac06db3bfaa8c66b09e42f13bae7607625e2ddd17ae5f`。
- 本次匿名汇总收据 SHA256：`8e683953e19da5459575a402f0749dcdd350c632cb4c4b28900c5e236aaa2934`。

schema 工件的历史状态不代表后续 pilot 尚未执行；本文只复用其固定元数据，不覆盖后续真实执行记录。

## 按角色与字段汇总

|角色|容量字段原名|不同组数|电池数|
|---|---|---:|---:|
|source|discharge_cap|18|32|
|source|discharge_ah|12|54|
|source 合计|两字段|30|86|
|sealed|discharge_cap|4|10|
|sealed|discharge_ah|3|27|
|sealed 合计|两字段|7|37|
|全体|discharge_cap|22|42|
|全体|discharge_ah|15|81|
|全体合计|两字段|37|123|

## 按 Cell Type 分层

下表每格为 **不同组数 / 电池数**；0 表示该元数据分层没有记录，不是数值审计失败。

|Cell Type|source discharge_cap|source discharge_ah|sealed discharge_cap|sealed discharge_ah|
|---|---:|---:|---:|---:|
|PA-b1|2 / 4|0 / 0|1 / 2|0 / 0|
|PA-b2|3 / 5|0 / 0|0 / 0|0 / 0|
|PA-b3|2 / 4|0 / 0|2 / 4|0 / 0|
|PB-b1|6 / 10|0 / 0|0 / 0|0 / 0|
|PB-b2|1 / 2|1 / 2|0 / 0|0 / 0|
|PC-b1|0 / 0|6 / 30|0 / 0|3 / 27|
|PC-b2|0 / 0|5 / 22|0 / 0|0 / 0|
|PD|4 / 7|0 / 0|1 / 4|0 / 0|

没有组跨容量字段名、Cell Type 或 source/sealed 角色，因此本表各层组数可相加，不存在同组跨字段重复计数。组是官方同类型/相近条件的重复测试分组；**计数不同组不等于已经证明统计独立或足够检验功效**。

字段与类型明显混杂：source 的 `discharge_cap` 涉及六种类型，`discharge_ah` 涉及三种类型，只有 PB-b2 在两种字段下均有记录且属于不同组。sealed 的 `discharge_ah` 全部是 PC-b1。不能把两字段结果差异归因于字段本身，也不能把这些 sealed 元数据当作已经验证泛化。

## 官方标准行规则：已有依据与明确缺口

|来源|可以确认|不能据此补出的规则|
|---|---|---|
|[作者数据 v2 readme](https://zenodo.org/records/20564372)，2026-06-05 修订 L12、L15–16，SHA256 `85f7d6d896307d7f1118888be88c103f734b728b14645ca9e9632dad8ea3eb03`|RPT 表为参照；容量/DCR 可能重复编号；时间戳用于定位，step_no 有时辅助容量 RPT 结束|没有逐字段“标准全放电”标志、统一 step 编号、重复行优先级、SOC/电压端点或 full/half-window 选择谓词|
|[官方 Parquet_analysis.py](https://zenodo.org/records/17654407/files/Parquet_analysis.py?download=1)，L9–24，SHA256 `b5528ca27867dc9adfc0ae3604333c76dbdf4c0c6917a7af0979bf5599d75c7c`|示例读取已有字段、导出与绘图|没有容量表行提取、C/3 全放电检测、重复 RPT 处理或窗口筛选代码；本次没有执行示例|
|[正式 SI 印刷 p14、Cycle-life testing](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf#page=15) 与 [p23、Fig.S4](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf#page=24)|RPT 包含 C/3 恒流放电，论文寿命定义使用 RPT 的 C/3 放电容量；C-rate 相对 nominal capacity 定义|这些是论文测试/目标层说明，不映射 `discharge_cap`/`discharge_ah` 的每条记录。SI 对两列精确字段名未检索到匹配，未找到从同编号多行中提取标准全窗口的规则|
|[Code Ocean 作者代码入口](https://doi.org/10.24433/CO.5569470.v1)|正式代码有公开入口；此前本次会话访问 capsule9957480 返回 403|本地未取得可核的完整作者源码，所以不能声称作者代码不存在选择逻辑，也不能用未经读取的代码关闭缺口|

因此，当前可写的是**已核可访问材料未提供可执行的标准 C/3 全放电表行选择规则**。不能直接把同 RPT 多行中的最高容量、最接近 nominal 的值、最后一行、最利于模型的窗口，或 `is_outlier/s` 当成标准行。尤其不能由字段名或与积分接近就推出完整 SOC/电压窗口；本次没有读取数值来验证或筛除任何半窗口记录。

## 对独立任务可行性的限定

优势：现有 schema 可在读取新数值前明确字段范围和组数；若以后以某一字段合同另立任务，可以事前清楚登记排除范围。风险：`discharge_cap` 的 source 仅 32 电池/18 组，且字段与类型混杂；`discharge_ah` 的 source 数量更多，但重复表行的窗口定义未由官方规则解决。两者都不能仅凭此表称为标准健康轨迹数据集。

若将部分字段建立独立任务，必须另行固定目标名称、标准行/事件资格、可得时刻、组级评估和强同信息基线，完整披露其类型适用范围及原研究开发暴露。**本文没有替换当前十例、没有建立新训练队列，也没有声称原研究或新独立任务已完成。** 置信度：匿名元数据计数为高；标准行资格与真实预测可用性尚未认证。

本次新增 RPT/sensor/sealed 数值读取、拟合、训练、scaler、模型样本、旧文件修改均为 0。
