# HCLD C01：P0 已完成，P1 执行登记

2026-10-18，Asia/Shanghai。完整包与 C 数据已补齐，先前缺包阻塞已解除。

**P0通过：576条前缀、20条固定source干预、138项工程测试、7组真实八源可学习性，以及七组GPU batch32/MAC检查。** 详情见 [P0报告](P0_REPORT.md)、[数据合同公开投影](DATA_CONTRACT.PUBLIC.json)、[P0验收](P0_VERIFICATION.json)。原先期报告的匿名归档见 `RESEARCH_REPORT_ENGINEERING_PARTIAL.PUBLIC.md`，旧负结果和原权重保持。

正式范围为七组×四历史任务×seeds42/2024，共56新fit；需先完成远端执行登记，再开训。全部source选模与独立权重重放封存后，才统一进行本批inner评分；outer/P2/P3/第三正式seed不自动运行。机器当前进展以 `EXPERIMENT_STATUS.json`、`PIPELINE_STATE.json` 及各单元真实工件为准，不把训练日志或选中权重单独当完成。

本报告登记时正式fit为0，尚无新的性能、退化信息增量或组件必要性结论。C认证只涉及提供数据产品上的前缀变换，不认证未知仪器级上游处理；继承cohort与历史开发暴露继续披露。

执行进度快照：2026-10-18 首task的两seed共14组全部source完成，前三task全部source完成，现运行第四task。正式source完成50/56，inner完成0，outer评估0。首task十四组独立重放最大query差异均为0；完整train352/val38、11次更新/epoch、预算40、早停和H_FULL的30/31epoch预热边界均通过。H_FULL两seed分支Adam step均3300、fusion均2970，准确排除前30epoch。此处只有source选模记录，不能据此主张泛化增益。新C标签保留旧EOL截尾之外的低容量记录，不能把其绝对MAPE与旧数据版本混排；source标签支持诊断另存 `SOURCE_LABEL_SUPPORT_DIAGNOSTIC.json`。

| 组别 | seed42完成/选中epoch | seed2024完成/选中epoch |
|---|---:|---:|
| B_S | 300/299 | 248/208 |
| B_R | 220/180 | 145/105 |
| B_CAT | 196/156 | 300/260 |
| H_FIXED | 166/126 | 244/204 |
| H_ALIGN | 300/284 | 300/278 |
| H_FULL | 300/286 | 300/292 |
| B_BMF | 80/39 | 88/48 |

优势：同信息数据、训练、模型与执行身份已可审查。风险：P1尚未完成，四域仍属开发证据。P0正确性置信度高，性能收益目前未知。
