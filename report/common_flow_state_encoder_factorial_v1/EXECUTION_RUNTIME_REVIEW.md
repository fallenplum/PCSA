# 实际运行平台补充

## 实际执行平台与selected来源

24条新增训练中，完整Windows轨迹10条，完整Linux轨迹13条，跨平台续训轨迹1条。8个OM16单元沿历史认证归档复用。

训练轨迹按实际成功更新区间记录。selected来源按实际source验证产生的origin记录，评价运行位置另列。

|单元|训练轨迹及逻辑更新区间|selected update|selected验证来源|评价方式与来源|
|---|---|---:|---|---|
|HUST_OM16_seed3407|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..4000] historical_training|3500|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|HUST_OM16_seed2024|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..2900] historical_training|1900|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|RWTH_OM16_seed3407|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..4000] historical_training|3700|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|RWTH_OM16_seed2024|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..4000] historical_training|3700|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_OM16_seed3407|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..4000] historical_training|3400|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_OM16_seed2024|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..2500] historical_training|1400|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_OM16_seed3407|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..2900] historical_training|1900|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_OM16_seed2024|historical_server_01(Linux/RTX A6000/2.9.1+cu128) [1..4000] historical_training|4000|historical_server_01(Linux/RTX A6000/2.9.1+cu128)|archive_reuse server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|HUST_PM16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..4000] normal|3500|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|HUST_PM16_seed2024|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..4000] normal|3400|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|RWTH_PM16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..3500] normal|2500|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|RWTH_PM16_seed2024|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..3700] normal|2700|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|ISU_ILCC_PM16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..4000] normal|3400|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|ISU_ILCC_PM16_seed2024|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..3400] normal|2400|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|MATR_PM16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..3600] normal|2600|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|MATR_PM16_seed2024|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..4000] normal|3400|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|HUST_OA16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..2800] normal|1800|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|HUST_OA16_seed2024|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..2500] normal|1500|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|selected_checkpoint_forward local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126)|
|RWTH_OA16_seed3407|local_01(Windows/NVIDIA GeForce RTX 4060 Laptop GPU/2.9.1+cu126) [1..100] normal → server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [101..101] materialized_local_INTENT → server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [102..3300] normal|2300|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|RWTH_OA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3900] normal|2900|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_OA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3400|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_OA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3700] normal|2700|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_OA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3100] normal|2100|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_OA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..2900] normal|1900|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|HUST_PA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3100] normal|2100|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|HUST_PA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3400|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|RWTH_PA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3300] normal|2300|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|RWTH_PA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3400|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_PA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3400|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|ISU_ILCC_PA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..3200] normal|2200|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_PA16_seed3407|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3700|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|
|MATR_PA16_seed2024|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128) [1..4000] normal|3800|server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|selected_checkpoint_forward server_01(Linux/NVIDIA RTX A6000/2.9.1+cu128)|

## 故障恢复与成本

|单元|可见唯一已提交attempt数|重复step记录数|step归档完整|收据成功更新|累计materialization记录最大值|原pending记录最大值|物理pending状态|
|---|---:|---:|---|---:|---:|---:|---|
|HUST_OM16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|HUST_OM16_seed2024|2900|0|True|2900|0|0|NOT_APPLICABLE|
|RWTH_OM16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|RWTH_OM16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_OM16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_OM16_seed2024|2500|0|True|2500|0|0|NOT_APPLICABLE|
|MATR_OM16_seed3407|2900|0|True|2900|0|0|NOT_APPLICABLE|
|MATR_OM16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|HUST_PM16_seed3407|4000|0|True|4000|36|1|UNKNOWN|
|HUST_PM16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|RWTH_PM16_seed3407|3500|0|True|3500|0|0|NOT_APPLICABLE|
|RWTH_PM16_seed2024|3700|0|True|3700|0|0|NOT_APPLICABLE|
|ISU_ILCC_PM16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_PM16_seed2024|3400|0|True|3400|0|0|NOT_APPLICABLE|
|MATR_PM16_seed3407|3600|0|True|3600|0|0|NOT_APPLICABLE|
|MATR_PM16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|HUST_OA16_seed3407|2800|0|True|2800|0|0|NOT_APPLICABLE|
|HUST_OA16_seed2024|2500|0|True|2500|0|0|NOT_APPLICABLE|
|RWTH_OA16_seed3407|3300|0|True|3300|1|1|UNKNOWN|
|RWTH_OA16_seed2024|3900|0|True|3900|0|0|NOT_APPLICABLE|
|ISU_ILCC_OA16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_OA16_seed2024|3700|0|True|3700|0|0|NOT_APPLICABLE|
|MATR_OA16_seed3407|3100|0|True|3100|0|0|NOT_APPLICABLE|
|MATR_OA16_seed2024|2900|0|True|2900|0|0|NOT_APPLICABLE|
|HUST_PA16_seed3407|3100|0|True|3100|0|0|NOT_APPLICABLE|
|HUST_PA16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|RWTH_PA16_seed3407|3300|0|True|3300|0|0|NOT_APPLICABLE|
|RWTH_PA16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_PA16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|ISU_ILCC_PA16_seed2024|3200|0|True|3200|0|0|NOT_APPLICABLE|
|MATR_PA16_seed3407|4000|0|True|4000|0|0|NOT_APPLICABLE|
|MATR_PA16_seed2024|4000|0|True|4000|0|0|NOT_APPLICABLE|

可见唯一attempt与成功更新按已提交记录去重。step归档不完整时，可见计数仅代表现存记录覆盖范围，完整成本仍参考source完成收据。materialization计数沿恢复收据的累计口径，跨快照取已报告最大值。CUDA event跨度包含主机排队及共享GPU争用。失败的未提交partial backward次数和耗时继续使用NA，显式恢复事件另见manifest的recovery_events。
RWTH_OA16_seed3407的本机完整checkpoint为update100，update101的本机INTENT在服务器materialize，后续成功更新从102继续。selected验证若来自100则使用本机origin，后续验证使用其实际服务器origin。HUST_PM16_seed3407既有恢复计数及seed2024早期未知partial backward成本一并保留。

## 四个研究问题的执行范围

1. D_M比较历史服务器OM16与本轮本机PM16，观察器增量同时伴随训练平台路径差异。D_A的HUST比较本机OA16与服务器PA16，其余三域双方的后续训练在服务器，RWTH3407仍含本机前段及INTENT恢复。
2. BACKBONE_O的HUST包含跨平台差异，其余三域为服务器类平台并保留历史节点、新节点及RWTH3407轨迹来源。BACKBONE_P四域均为本机PM16与服务器PA16。I同时带有这些执行路径变化。
3. 每域与近远端风险按该单元的完整训练轨迹和selected验证origin解释。selected所在平台、最后训练平台及完整训练路径分别保留。
4. observer公共初值由原canonical恢复，跨CPU的P分支还通过认证的未训练Windows CPU四张量projection归档恢复，并核对八项原锁完整初值hash。实际训练平台与恢复路径仍随部分结构比较共同变化。结构贡献的解释限定在本次记录的执行条件下。
