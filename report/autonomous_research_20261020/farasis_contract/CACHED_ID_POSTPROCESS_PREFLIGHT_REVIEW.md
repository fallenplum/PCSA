# 缓存编号后处理：独立执行前复核

日期：2026-10-21。结论：**PASS，限固定十例已完成缓存的编号与候选对应描述。** 未发现阻止该范围执行的缺陷；本次未读真实缓存数值、未执行真实prepare/run、未打开raw/XLSX/Arrow，未改被审工件或旧reader。

|工件|SHA256|
|---|---|
|scripts/postprocess_farasis_cached_event_ids.py|e8785e35b40dcea37fadf4795b68f5268ff69c8397092b46c8c233d66edceac2|
|CACHED_ID_POSTPROCESS_PROTOCOL.md|fffa9e15b279c7f97110b3e3217beecd826eae86c8a80c3444ae4467b574ecea|
|tests/test_farasis_cached_event_ids.py|5a8cff7d992569d78aa3a12d253c132c61c94b4f7d120ec0ac5746552a3d5fef|
|CACHED_ID_POSTPROCESS_ACCEPTANCE.json|49c1e704bc5a7f3e663f69b576dd4129301ec6139dd9d99d7b1ce27ac314a63a|

源码、协议和测试哈希与验收一致。独立运行原人工集合：`python -m pytest tests/test_farasis_cached_event_ids.py -q --basetemp=.cache/farasis_cached_ids_independent_preflight`，**10/10 PASS，pytest 0.67秒**；没有新增测试矩阵，真实配对/比值计算和拟合均为0。

已核实：

- 固定原selection/manifest和P01–P10 source角色，等待十例坐标阶段最终barrier，逐例旧RPT白名单JSON、新events及RESULT均哈希绑定；没有原数据或Arrow reader。prepare不计算配对/比值，run重核准备身份并独占claim，失败保留当前case及实际完成数，不自动重试。
- canonical只接受登记的非负精确整数、整数表示字符串及外围去空白后大小写不敏感完整`rpt([0-9]+)`；不扩内部空白、分隔符、指数、全角数字或后缀。原值、规则与拒绝原因保留，重复表行不去重。
- ID相同但时间在外/未解析的候选保留；时间在内而ID缺失/冲突的诊断候选也保留，不nearest匹配、不用容量比选单一事件。容量与DCR时间分别处理，不以DCR时刻替容量时刻。
- 0.99–1.01含边界，只有预登记ID+容量时间支持、候选闭合长且净电压下降的step进入该描述计数。正负积分比均保留；不按比值删pair或产生cohort/target/quality mask。pair数、表记录数和step数分别统计，不能把重复pair当独立电池。
- 真实编号、source、容量、时刻、Ah及比值只写私有JSONL；公开只含匿名病例计数、规则与哈希。旧reader、旧结果及源文件不覆盖。

优势是修复表示差异而不改既有数值结果或选择关系；风险是canonical相同仍不等于唯一事件，时间落块内不等于测试完成，接近1不单独认证单位、极性、完整放电或共同条件。格式修复也不授予历史容量可用性、模型前缀或在线发布资格。

工程/人工行为判断置信度为高；真实十例的对应与单位兼容结果尚未由本复核执行。本PASS不越过十例最终barrier，不授权新增raw读取、训练、阈值搜索或扩充别名；root完整审查并发布后才可实际运行。
