# Kim仪器与记录字段：有限原始来源核验

2026-10-21。**仪器品牌/型号，以及DataSequence、TotTime的厂商语义仍未认证。不能用字段名称猜仪器，也不能据此取消clock风险。** 本文件不改变record-order V2、原strict-clock STOP或训练合同。

|本轮访问|实际结果|
|---|---|
|3次限定原文检索：DOI＋cycler、完整题名＋DataSequence、DOI＋Experimental|前两项无结果；第三项返回[正式RSC原文](https://pubs.rsc.org/en/content/articlehtml/2025/ee/d4ee04787g)的官方索引段落，可读诊断/顺序设计/结论，但未定位仪器型号或字段定义|
|正式HTML直接打开1次|403；未取得完整正文。此前两个403 PDF端点均未重试，也未代理获取付费内容|
|固定[官方源码v1.0.0](https://github.com/psalmschoi/Degradation-path-prediction-under-dynamic-operations/tree/v1.0.0)|重新检查两套processing的代码单元、两份functions与README；DataSequence/TotTime均0处提及。代码按TotCycle/Type/StepNo选择记录，不能替代时钟或采集序号的正式定义|
|[作者数据V2说明](https://data.mendeley.com/datasets/h2y7mj4kt7/2)|既有读取提供产品/实验序列信息，未提供已认证的仪器导出字段字典；本轮未读任何新记录|

**目前能说：**记录字段支持确定性的提供文件顺序/协议槽加工，作者代码可以解释特定容量/DI选择规则。**目前不能说：**DataSequence就是不可逆的真实采集时序，TotTime是不会重置/同步/舍入的单调物理时钟，或已观察到的回退属于已知仪器正常行为。本轮所读范围未定位这些解释，不等于作者完整正文/SI必然没有报告。

下一阶段若要从记录顺序升级到真实在线可得，最小补证是可溯源的作者导出schema，或先确定仪器及软件版本、再取得其官方字段说明；目前品牌未知，故未任意选厂商手册作背书。不为当前离线预测追加这一前置要求。

**优势：**保留可复核的记录产品任务，不混淆仪器语义与模型误差。**风险：**提供顺序不自动认证真实时间；H/HDI共享风险也不保证抵消。置信度高于访问范围和源码未定义这些字段的事实；仪器归属与在线语义保持未知。

回执相对缓存：`.cache/autonomous_research_20261020/literature/kim_instrument_sources_20261021/ACCESS_SUMMARY.json`。查询到此停止；新增原始/8例高动态读取、forward、fit、Git均0。独立verifier保持冻结。
