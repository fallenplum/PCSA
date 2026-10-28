# 零训练复核与私密工件边界

本分支以`8a1cf83c795ce5bf89fb33e8103f6f4a7ebc1780`为父系历史，不覆盖原bridge结果。统一容量观测规则在新比较前提交并推送于`22867ec39e9785e2be97bde75984c8890a6b64a2`。规则JSON、Markdown和分类代码的SHA绑定在一起，扫描器另绑定自己的执行版本。

## 运行条件

- Python环境：本机已核Python/NumPy环境；主体只用标准库和NumPy，不构造神经模型、不反序列化权重、不重新拟合Ridge。
- 必须本地具备旧bridge的P0 manifest、576电池源文件与来源manifest、输入/target/scaler包、36神经selected预测、12Ridge预测、旧source/inner receipt及原权重文件。权重仅按字节校验；缺少私密工件时不能声称仅凭公开仓库即可复现数值。
- 原始源、旧缓存和旧报告只读。新逐点支持、真实身份映射、逐电池标签/风险及日志仅落在新命名的`.cache/target_observation_validity_20261028/`忽略目录。
- supplied-cycle沿用产品坐标，不声称恢复原物理循环；容量支持不等于认证健康状态，operational capacity proxy的工况风险仍存在。

## 固定执行顺序

在本分支根目录、具备认证私密工件时执行：

```powershell
python scripts/audit_target_observation_support.py
python scripts/repair_target_observation_priority.py
python scripts/recompute_frozen_target_support.py
python scripts/finalize_target_observation_validity.py
```

第一步验证已冻结规则并生成逐电池支持摘要；可按原规则与源哈希恢复已完成的cell。第二步执行已登记的占位判定优先级实现修复：按reason筛选1块电池重读，其余575块复用，保留V1。第三步先核训练/选模依赖、复放L，再计算L0/V/U与同电池分析。最后一步验证旧文件未变、零训练边界与六项交付，然后输出唯一主要研究决定。

现有规则锁不得覆写；代码修复需要保留版本记录，不能为某模型收益改支持规则。重新评分不重新选择checkpoint或alpha。神经selected/resume两个状态不等于全epoch候选，不能借其承诺完整零训练重选。

## 验收与共享

纯合成验收覆盖占位/charge carry、rest容量尾段、非连通时间段、低容量、低倍率不确定态、448 Query命中、监督哈希、过滤公式、插值、同电池队列和配对电池bootstrap。实际工件另核身份和字节哈希。

公开只包含代码、规则、测试、按域/任务/seed/跨度聚合的结果和脱敏单元清单。原始数据、逐电池标签/预测、权重、凭证与私人绝对路径不提交。原P1 NO-GO保持历史身份；本次是已暴露开发数据上的冻结权重观测支持敏感性分析，没有恢复盲测身份。
