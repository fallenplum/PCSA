# 全队列目标观测支持汇总

576块登记电池统一规则；初次扫描每cell读取一次，context复用。占位判定优先级修复额外按reason筛选1cell重读，保留V1，其他575cell认证复用。表中每点只计一次，不把重复任务/seed当成独立观测。

|域|电池|旧评分点|supported|invalid|uncertain|V内origin unknown|
|---|---:|---:|---:|---:|---:|---:|
|CALCE|5|2524|2524|0|0|0|
|HUST|44|78610|78610|0|0|1|
|ISU_ILCC|142|146759|135074|3|11682|37|
|MATR|103|70805|70798|0|7|12|
|MICH|30|6893|6893|0|0|0|
|RWTH|48|26954|26927|8|19|4|
|SNL|32|23799|23789|0|10|8|
|Stanford_2|101|62540|62540|0|0|2|
|Tongji|69|18520|18510|0|10|2|
|UL_PUR|2|223|223|0|0|0|

本地逐点NPZ包含canonical_cycle、coordinate_present、三态、value origin、测量语义、原target值及编码、原mask和三个[context,cycle]监督/评分成员矩阵。真实身份、逐点值与路径均保留私密忽略目录。

终点后候选按endpoint_status_strata分层，包含原来可能合理按阈值停止后的观测，不能把候选总数等同错误截断损失。没有恢复新标签，也没有认证完整80% EOL。

record_local分类仅指当前产品FP32数值一致，不证明历史生成脚本。未知值加工来源不使已有容量支持点进入U；参考容量认证不从operational proxy推导。原processed数值没有补齐、改写或与anchor对齐。
