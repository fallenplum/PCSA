# A–D 只读审查复核

PCSA工作树：`D:/develop/patchtst/battery_ai/_soh_evidence_review_worktree`；base `6e78844d3cf22fcde40e55189c13c29fe533e533`。目录批次名沿用归档基准，实际查阅与下载时间在来源JSON中记录。

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/audit_research_review.py probe
& 'D:/Anaconda/envs/tslib/python.exe' scripts/audit_research_review.py verify
```

probe只从SHA固定的ShifTS公开文件提取RevIN/Warpper两个类，配合本地dummy，验证训练代理与推理输入边界及均匀logits边界；无电池数据、无optimizer。IC²ML singleton softmax和A的Tongji未来依赖合成算式另记录在各来源JSON；它们不属于新模型训练/电池预测。

verify核对A的43份来源、B的216个既有输入SHA/1329项数值一致性记录、26个固定论文代码文件、3份PDF身份、矩阵完整性以及原SMHT归档科学工件身份。4份折cache的opaque SHA已在A实际核对一次；verify读取该核验记录，不重复解压或加载数组。已有40个SMHT DONE不能变为新fit计数。报告文件的“审查完成”不表示上游因果性已通过或候选训练已完成。

本机公共缓存为`.cache/research_review_20261017/`，不入Git。论文下载URL、作者仓库commit、逐文件URL/Git blob及SHA在C的两个SOURCES.json中；若迁移机器，按同一版本取回对应文件后核SHA。缓存缺失时应如实报告本地来源不可复核，不能跳过并写PASS。BatLiNet出版社CodeOcean v2的403已记录，不用其他版本静默冒充。

A/B还引用原工作区的历史构建器、预处理摘要、已有指标CSV及M8工作树；这些绝对路径及SHA保留于各INPUTS/EVIDENCE.json。它们是本机归档依赖，不宣称这一个新分支包含全部原始数据或历史权重。既有代码片段可辅助审阅，但不补足未封闭的逐PKL/逐点身份链。

本轮不包含数据重建、新split、新训练/推理或outer评价命令；scope见configs/RESEARCH_REVIEW_SCOPE_LOCK.json。D仅是条件草图，不能作为自动运行配置。N46/SMHT停止边界保留，后续修复数据合同也不抹去已有开发暴露。
