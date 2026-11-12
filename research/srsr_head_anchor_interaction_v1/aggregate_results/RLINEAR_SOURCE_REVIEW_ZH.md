# RLinear 30单元 source 审查

**30项source训练、初始化身份、选模及登记梯度核验通过，当前结果具有继续保留为任务适配基线的依据。工程验收置信度高，性能差异的单一机制归因置信度低。**

本次读取已归档fit、history、source replay及执行审计元数据，独立复算1,195个验证候选的选模状态与耐心计数，并核验30份selected文件SHA。模型前向、预测数组解码、checkpoint张量反序列化和新增优化器更新均为0。逐更新采样、分母、selected张量形状检查复用原完整执行审计。

## 核查结果

| 项目 | 已核证据 |
|---|---|
| 正式训练 | 10折×3种子，共30次完成，119,500次成功更新 |
| 数据与监督 | VIQ-only，固定1200通道记录特征，BOTH encoded MSE及原多前缀支持 |
| 模型身份 | 官方固定提交、共享100→129时间Linear、RevIN及1200→1任务读出，16,630参数 |
| 初始与selected身份 | 各seed初值符合认证归档，30份selected与fit及source replay的SHA绑定一致 |
| source选模 | 1,195候选独立复算一致，selected更新范围2,500–4,000，update0排除 |
| 梯度 | 1,255个登记诊断覆盖最初两步及每100步，六个参数张量均有有限非零梯度 |
| 模块激活 | 时间Linear、RevIN仿射与SOH共享读出在全部登记诊断均激活 |
| 数值与停止 | AMP skip为0，29项达到4,000上限，2项满足耐心条件，其中1项同时达到上限 |
| 历史工程事件 | 保留3次初始缺少FAIR FP32非参数标记的入口失败，兼容证书记录初值、算子、精度与BOTH监督身份 |

source选模指标从首次100步验证到selected改善0.848113–2.296883个百分点。末次验证比selected高0–0.640409个百分点，平均高0.200399个百分点。该回升由登记的source选模保留较早checkpoint处理。history中没有同口径的完整训练集风险曲线，验证后期变化应描述为验证波动或回升。

表中的fold是被留出目标来源的任务标识，数值来自该任务其余来源的source-validation池。不同LODO的source上下文重叠，三种子重复使用相同电池，30项审查记录不能解释为30份独立泛化验证。

## 结果解释边界

RLinear-VIQ保留了作者核心算子，同时增加VIQ到SOH的任务读出，采用本轮统一FAIR预算。结果适用于这个完整适配身份。主报告保留其总体风险和ISU_ILCC、MATR、MICH的有利域，以及HUST、RWTH、SNL的代价。

该比较同时改变模型容量、时间仿射函数类、跨特征读出、RevIN统计和预测头约束，尚缺逐项隔离证据。RLinear在部分来源的劣势无法据此直接归于某一个模块。RevIN在中间特征空间执行逆变换，绝对尺度经该路径重新参与SOH读出，整体结果也不足以证明归一化必然丢失全部尺度信息。

固定训练合同可能影响函数类的优化结果，当前source曲线与梯度证据支持“确实进行了有效优化并正确执行source选模”。这些证据没有建立所有超参数设置下的最优性，也没有建立经典过拟合诊断。当前审查支持保留包括不利域在内的完整结果。

## 证据身份

- 主source seal SHA256为 `18022f9acb24dfac88b8e8099440dc00e4a471510ceefb3d3384ce80da7a5a31`。
- 复用的全源执行审查SHA256为 `67b60a06ad2b30c512b7e5da71588d3acca1ac7389284b36fe448c7f53099651`。
- RLinear FP32标记兼容认证SHA256为 `58a595c60ed4249d7b7f32062b619d9f7ac7fd9bbc28a103c46ebaa177f8c8bb`。
- 独立选模审查代码SHA256为 `583290b8368290c444c437e4039a82b133f7bfae7b3233a81fb2595df9b96d88`。

机器可读结论保存在 `RLINEAR_SOURCE_AUDIT.json`，30个任务的source风险、更新数与selected身份保存在 `RLINEAR_SOURCE_UNITS.csv`。两文件均未包含电池ID或私有绝对路径。

`RLINEAR_SOURCE_AUDIT.json` SHA256为 `db43f947a4195e32390e1ccf201ae07cf3e6e54c621d5769d33ebfb76284d918`。`RLINEAR_SOURCE_UNITS.csv` SHA256为 `810f0c24113184678da36690fe1bc5bce759eea6c1fc5ab91f78804776e957a7`。
