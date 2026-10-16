# 首阶段标签告警解释与队列边界补充

本补充优先解释首阶段报告中HUST/MATR/ISU的标签告警；原v10数据、标签及本地提交409c4a70保持不变。

此前完整TRAIN-only重放已完成：HUST47条全部以末20周期外推精确复现；MATR102条全部精确，其中54条observed、48条extrapolated。ISU144条按nominal×SOC-span口径49条精确、3条差1、92条差异>1；initial-capacity诊断使95条非精确记录全部精确，却使35条原精确记录失配。不得据告警删样本，也不得逐电芯选择最吻合旧标签的规则。详见同目录 `recovery_train_labels_20261016/TRAIN_ONLY_LABEL_REVIEW_ZH.md` 和汇总JSON。

冻结v10脚本用 `Qd_max/(nominal×SOC_span)`，span=0时取1；终点坐标为保留列表位置+1。末端SOH在(0.8,0.825)时用末20周期拟合位置对SOH，在0.8处预测并截断为整数。因此HUST标签超记录与MATR“未越阈但标签未超记录”均可符合官方外推设计。当前结论仅覆盖已核验TRAIN记录，不推广为所有来源、测试电芯或物理终点均已确认。

ISU `clean_cell` 删除RPT后的相关循环并重编号；冻结审计已使用SOC span，差异不能归因于漏除span。作者曾指出Zenodo的ISU更新遗漏、建议使用HuggingFace版本；这是下载来源追溯线索，不自动解释本地混合容量参考，也不构成批量下载或改标理由。[issue 13作者回复](https://github.com/Ruifeng-Tan/BatteryLife/issues/13#issuecomment-3435439337)

作者确认部分split lists早于资格过滤生成；loader会动态排除缺标签及寿命<=100的记录。[issue 20作者回复](https://github.com/Ruifeng-Tan/BatteryLife/issues/20#issuecomment-3670226909) 下一轮主复现必须先按冻结loader规则生成eligible身份清单，并在K=10/20/50/100保持同一cohort。若另研究低K可见的早衰样本，应作为新population单列，不能解释成同群体采集成本收益。HUST/MATR仍是已使用的开发源，不是未见确认域。

CALB v11修正独立追溯，不在本次TRAIN-only重放内。主复现保留官方冻结v10 eligible labels，版本敏感性另列。总寿命标量回归与既有SOH轨迹预测分开报告，所有正式test模型评分仍为0。

发布说明：本轮仅分批发布核心代码、配置、测试、报告及精简结果，不声称原53文件或补充包63文件全部上传。大型完整审计附件暂留本地，具体状态、大小和SHA256见 `PUBLICATION_INDEX.json`。API逐文件提交与本地409c4a70的SHA不同，内容映射逐项核对。原 `data_summary.json.raw_frozen` 保留初始审计描述，其中“其他资产仅stat”已经被后续完整清单与 `immutability.json` 的1570文件SHA256冻结证据补充；不应把该旧描述作为最终冻结范围。
