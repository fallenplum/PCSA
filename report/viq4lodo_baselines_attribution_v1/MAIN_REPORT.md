# 严格VIQ四LODO：强基线与误差归因闭环

**本轮完成8/8新增神经训练，0新增Ridge；保留原EPO不晋级，停止在本任务后自动搜索新模型。** 本报告的模型比较不把历史目标成绩改成选模依据。

## 完成范围与信息合同

复用原四折和首100条provided records的记录局部VIQ/point_valid、每折source-train scaler、原标签与冻结容量支持。没有输入SOH100、SOH历史、额定容量、化学/温度/工况、数据集ID、未来有效长度或寿命。上游相位支持仍继承静态额定容量阈值，不能称全加工链从未使用元数据。

实际新增8个fit，成功更新合计2763；AMP溢出跳过1次，零新增Ridge、零真实数据调试更新。训练失败0、未启动0。旧20个EPO和8个Ridge网格均复用；24个原条件确认未触发，本轮没有补种子或续训旧ISU-B1。

source选模为固定K100全未来点加权native MAPE；报告为每电池宏、每source等权、四context等权。source-validation为191次出现、56个不同提供ID，不能当191个独立电池；目标为337块不同提供ID、四个历史曝光困难来源，不能当十域平均或新盲测。

## 八个新增训练单元

| 留出context | 模型 | 实际epoch | 选中epoch | 成功更新 | 溢出跳过 | 停止原因 | 选中源点MAPE% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ | 250 | 248 | 250 | 0 | EPOCH_CAP | 2.325299 |
| HUST | BatteryMFormer-VIQ | 116 | 86 | 464 | 0 | PATIENCE | 2.242851 |
| RWTH | CPTransformer-VIQ | 250 | 249 | 250 | 0 | EPOCH_CAP | 2.491837 |
| RWTH | BatteryMFormer-VIQ | 110 | 80 | 440 | 0 | PATIENCE | 2.366345 |
| ISU_ILCC | CPTransformer-VIQ | 250 | 242 | 250 | 0 | EPOCH_CAP | 2.263442 |
| ISU_ILCC | BatteryMFormer-VIQ | 103 | 73 | 411 | 1 | PATIENCE | 2.078394 |
| MATR | CPTransformer-VIQ | 250 | 249 | 250 | 0 | EPOCH_CAP | 2.279661 |
| MATR | BatteryMFormer-VIQ | 112 | 82 | 448 | 0 | PATIENCE | 2.121054 |

到达epoch上限只表示预算结束，不表示收敛。两类模型有效batch/辅助监督/参数量与旧Mamba不同，不能称参数或优化预算匹配的因果消融。

## 统一主表

原Direct Head完整5000输出保留，但只取128个固定query后按旧协议插值评分；另外4871个无主损失梯度行不进入主表。原raw_dense另存。主未来损失沿用encoded MSE，公共起点按新任务书使用native MSE权重1，相当于旧encoded起点项的0.04；因此新旧目标并非完全一致。BatteryMFormer还保留原source-train专属100×dense recovery与10×memory alignment。

### SOURCE_VAL_PRIMARY

| 模型 | MAPE% | native MAE | native RMSE | 有符号偏差 | 水平MSE | 去均值残余MSE |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 1.901641 | 0.016798 | 0.022239 | 0.006465 | 0.000300 | 0.000385 |
| B1 | 2.159090 | 0.019107 | 0.025089 | 0.008408 | 0.000387 | 0.000484 |
| B3 | 2.119421 | 0.018860 | 0.024672 | 0.004164 | 0.000356 | 0.000476 |
| B4 | 2.119420 | 0.018860 | 0.024672 | 0.004164 | 0.000356 | 0.000476 |
| RAW_SUMMARY | 2.301359 | 0.020347 | 0.026911 | 0.004426 | 0.000568 | 0.000695 |
| PATH_SUMMARY | 2.956107 | 0.026062 | 0.032099 | -0.002265 | 0.001161 | 0.003597 |
| CPTransformer-VIQ | 2.272403 | 0.020248 | 0.025228 | 0.006751 | 0.000474 | 0.000420 |
| BatteryMFormer-VIQ | 2.250317 | 0.019962 | 0.024693 | 0.004825 | 0.000409 | 0.000405 |

### TARGET_TEST_HISTORICALLY_EXPOSED

| 模型 | MAPE% | native MAE | native RMSE | 有符号偏差 | 水平MSE | 去均值残余MSE |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 9.864475 | 0.091650 | 0.098339 | 0.023088 | 0.011261 | 0.001697 |
| B1 | 9.420602 | 0.088541 | 0.092703 | 0.006284 | 0.010909 | 0.000992 |
| B3 | 10.357745 | 0.097182 | 0.101706 | -0.018216 | 0.013403 | 0.001433 |
| B4 | 10.357746 | 0.097182 | 0.101706 | -0.018216 | 0.013403 | 0.001433 |
| RAW_SUMMARY | 48.541452 | 0.455348 | 0.492900 | -0.353758 | 0.458273 | 0.196848 |
| PATH_SUMMARY | 76.664046 | 0.705054 | 0.834026 | -0.011928 | 0.766697 | 0.594104 |
| CPTransformer-VIQ | 13.590759 | 0.123364 | 0.130442 | 0.015291 | 0.022363 | 0.001905 |
| BatteryMFormer-VIQ | 11.720566 | 0.107252 | 0.112637 | 0.027443 | 0.013871 | 0.001311 |

### 四个目标来源逐域结果（历史曝光描述）

| 目标来源 | 模型 | 电池 | 评分点 | MAPE% | native MAE | native RMSE | 偏差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | B0 | 44 | 78610 | 8.999264 | 0.091971 | 0.099820 | -0.087904 |
| HUST | B1 | 44 | 78610 | 12.214565 | 0.123840 | 0.130483 | -0.123525 |
| HUST | B3 | 44 | 78610 | 14.939135 | 0.150675 | 0.155987 | -0.150657 |
| HUST | B4 | 44 | 78610 | 14.939135 | 0.150675 | 0.155987 | -0.150657 |
| HUST | RAW_SUMMARY | 44 | 78610 | 40.490779 | 0.407047 | 0.429189 | -0.406358 |
| HUST | PATH_SUMMARY | 44 | 78610 | 59.605186 | 0.601198 | 0.748316 | -0.272452 |
| HUST | CPTransformer-VIQ | 44 | 78610 | 15.824604 | 0.160763 | 0.173542 | -0.160292 |
| HUST | BatteryMFormer-VIQ | 44 | 78610 | 13.071670 | 0.133269 | 0.144487 | -0.132312 |
| RWTH | B0 | 48 | 26927 | 3.647029 | 0.031648 | 0.038885 | 0.027067 |
| RWTH | B1 | 48 | 26927 | 1.968698 | 0.016821 | 0.018118 | 0.015777 |
| RWTH | B3 | 48 | 26927 | 3.129197 | 0.026688 | 0.027348 | -0.026681 |
| RWTH | B4 | 48 | 26927 | 3.129215 | 0.026688 | 0.027348 | -0.026682 |
| RWTH | RAW_SUMMARY | 48 | 26927 | 18.480358 | 0.155933 | 0.159499 | 0.155933 |
| RWTH | PATH_SUMMARY | 48 | 26927 | 76.324842 | 0.642446 | 0.767166 | -0.486852 |
| RWTH | CPTransformer-VIQ | 48 | 26927 | 28.374178 | 0.240357 | 0.241234 | 0.240357 |
| RWTH | BatteryMFormer-VIQ | 48 | 26927 | 19.703451 | 0.167212 | 0.167661 | 0.167212 |
| ISU_ILCC | B0 | 142 | 135074 | 11.050361 | 0.098008 | 0.106012 | 0.008215 |
| ISU_ILCC | B1 | 142 | 135074 | 9.824849 | 0.087621 | 0.093347 | 0.007292 |
| ISU_ILCC | B3 | 142 | 135074 | 11.280049 | 0.100346 | 0.109016 | -0.005545 |
| ISU_ILCC | B4 | 142 | 135074 | 11.280049 | 0.100346 | 0.109016 | -0.005545 |
| ISU_ILCC | RAW_SUMMARY | 142 | 135074 | 11.254217 | 0.101959 | 0.131956 | -0.030515 |
| ISU_ILCC | PATH_SUMMARY | 142 | 135074 | 6.992953 | 0.062458 | 0.068575 | 0.022384 |
| ISU_ILCC | CPTransformer-VIQ | 142 | 135074 | 6.615780 | 0.059970 | 0.067294 | -0.013373 |
| ISU_ILCC | BatteryMFormer-VIQ | 142 | 135074 | 6.012955 | 0.054089 | 0.059242 | 0.006568 |
| MATR | B0 | 103 | 70798 | 15.761248 | 0.144974 | 0.148638 | 0.144974 |
| MATR | B1 | 103 | 70798 | 13.674297 | 0.125881 | 0.128863 | 0.125590 |
| MATR | B3 | 103 | 70798 | 12.082597 | 0.111018 | 0.114473 | 0.110018 |
| MATR | B4 | 103 | 70798 | 12.082586 | 0.111018 | 0.114473 | 0.110018 |
| MATR | RAW_SUMMARY | 103 | 70798 | 123.940454 | 1.156453 | 1.250955 | -1.134091 |
| MATR | PATH_SUMMARY | 103 | 70798 | 163.733202 | 1.514116 | 1.752045 | 0.689208 |
| MATR | CPTransformer-VIQ | 103 | 70798 | 3.548475 | 0.032365 | 0.039699 | -0.005528 |
| MATR | BatteryMFormer-VIQ | 103 | 70798 | 8.094190 | 0.074436 | 0.079159 | 0.068302 |

历史六baseline的信息/预处理不一致，仅在HISTORICAL_BASELINES_REFERENCE.csv独立保留身份，不混入同信息胜负计数。表中两个新适配版本不继承历史原权重或历史成绩。

### SOURCE_VAL_PRIMARY：近远端与同电池风险

| 模型 | 窗口 | 支持出现数 | MAPE% | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| B0 | near | 191 | 1.070442 | 0.009917 | 0.010776 |
| B0 | far1000 | 122 | 2.711112 | 0.023416 | 0.026464 |
| B1 | near | 191 | 1.244255 | 0.011644 | 0.012440 |
| B1 | far1000 | 122 | 2.780735 | 0.024130 | 0.027706 |
| B3 | near | 191 | 1.217822 | 0.011479 | 0.012386 |
| B3 | far1000 | 122 | 2.851672 | 0.024823 | 0.028206 |
| B4 | near | 191 | 1.217817 | 0.011478 | 0.012386 |
| B4 | far1000 | 122 | 2.851671 | 0.024823 | 0.028206 |
| RAW_SUMMARY | near | 191 | 1.457882 | 0.013610 | 0.014279 |
| RAW_SUMMARY | far1000 | 122 | 4.118289 | 0.035162 | 0.042866 |
| PATH_SUMMARY | near | 191 | 1.994169 | 0.018627 | 0.019749 |
| PATH_SUMMARY | far1000 | 122 | 4.058335 | 0.034596 | 0.038998 |
| CPTransformer-VIQ | near | 191 | 1.791576 | 0.016966 | 0.017833 |
| CPTransformer-VIQ | far1000 | 122 | 3.341675 | 0.028657 | 0.032547 |
| BatteryMFormer-VIQ | near | 191 | 1.602293 | 0.014932 | 0.015755 |
| BatteryMFormer-VIQ | far1000 | 122 | 3.294622 | 0.028260 | 0.031417 |

near为提供记录101–200，far1000为501–1000，均不是已核实的物理循环间隔。同电池比较只用两窗口支持交集，近端全部电池和远端较小队列不直接作配对。

| context | 候选 | 对照 | 同电池数 | 均改善 | 近好远差 | 近差远好 | 均恶化 | 同电池近端MAE减小 | 同电池远端MAE减小 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ | B0 | 33 | 3 | 4 | 12 | 14 | -0.007007 | -0.006512 |
| HUST | CPTransformer-VIQ | B1 | 33 | 9 | 8 | 11 | 5 | -0.005675 | -0.004316 |
| HUST | BatteryMFormer-VIQ | B0 | 33 | 5 | 8 | 8 | 12 | -0.001837 | -0.004825 |
| HUST | BatteryMFormer-VIQ | B1 | 33 | 7 | 10 | 9 | 7 | -0.000504 | -0.002629 |
| RWTH | CPTransformer-VIQ | B0 | 32 | 5 | 5 | 9 | 13 | -0.009452 | -0.004440 |
| RWTH | CPTransformer-VIQ | B1 | 32 | 6 | 4 | 8 | 14 | -0.007157 | -0.004420 |
| RWTH | BatteryMFormer-VIQ | B0 | 32 | 3 | 10 | 8 | 11 | -0.004646 | -0.003842 |
| RWTH | BatteryMFormer-VIQ | B1 | 32 | 7 | 11 | 5 | 9 | -0.002351 | -0.003822 |
| ISU_ILCC | CPTransformer-VIQ | B0 | 25 | 3 | 3 | 5 | 14 | -0.010577 | -0.007089 |
| ISU_ILCC | CPTransformer-VIQ | B1 | 25 | 4 | 5 | 4 | 12 | -0.007940 | -0.009083 |
| ISU_ILCC | BatteryMFormer-VIQ | B0 | 25 | 1 | 7 | 5 | 12 | -0.005541 | -0.007483 |
| ISU_ILCC | BatteryMFormer-VIQ | B1 | 25 | 2 | 5 | 4 | 14 | -0.002904 | -0.009476 |
| MATR | CPTransformer-VIQ | B0 | 32 | 2 | 3 | 12 | 15 | -0.009060 | -0.002921 |
| MATR | CPTransformer-VIQ | B1 | 32 | 3 | 1 | 10 | 18 | -0.010458 | -0.000287 |
| MATR | BatteryMFormer-VIQ | B0 | 32 | 8 | 4 | 9 | 11 | -0.004298 | -0.003228 |
| MATR | BatteryMFormer-VIQ | B1 | 32 | 8 | 7 | 8 | 9 | -0.005695 | -0.000594 |

### TARGET_TEST_HISTORICALLY_EXPOSED：近远端与同电池风险

| 模型 | 窗口 | 支持出现数 | MAPE% | MAE | RMSE |
| --- | --- | --- | --- | --- | --- |
| B0 | near | 337 | 9.462056 | 0.092737 | 0.093032 |
| B0 | far1000 | 288 | 10.328393 | 0.094997 | 0.096465 |
| B1 | near | 337 | 8.313701 | 0.082889 | 0.083189 |
| B1 | far1000 | 288 | 10.359411 | 0.096673 | 0.097749 |
| B3 | near | 337 | 8.655555 | 0.086577 | 0.086827 |
| B3 | far1000 | 288 | 10.975909 | 0.102842 | 0.104255 |
| B4 | near | 337 | 8.655562 | 0.086577 | 0.086827 |
| B4 | far1000 | 288 | 10.975908 | 0.102842 | 0.104255 |
| RAW_SUMMARY | near | 337 | 49.548914 | 0.484877 | 0.487340 |
| RAW_SUMMARY | far1000 | 288 | 50.861205 | 0.466601 | 0.474400 |
| PATH_SUMMARY | near | 337 | 46.393284 | 0.456587 | 0.481229 |
| PATH_SUMMARY | far1000 | 288 | 91.984046 | 0.827562 | 0.944026 |
| CPTransformer-VIQ | near | 337 | 11.229272 | 0.108425 | 0.109498 |
| CPTransformer-VIQ | far1000 | 288 | 16.611134 | 0.150121 | 0.152045 |
| BatteryMFormer-VIQ | near | 337 | 10.956758 | 0.106134 | 0.106682 |
| BatteryMFormer-VIQ | far1000 | 288 | 13.776305 | 0.124819 | 0.126752 |

near为提供记录101–200，far1000为501–1000，均不是已核实的物理循环间隔。同电池比较只用两窗口支持交集，近端全部电池和远端较小队列不直接作配对。

| context | 候选 | 对照 | 同电池数 | 均改善 | 近好远差 | 近差远好 | 均恶化 | 同电池近端MAE减小 | 同电池远端MAE减小 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | CPTransformer-VIQ | B0 | 44 | 0 | 3 | 0 | 41 | -0.035363 | -0.106959 |
| HUST | CPTransformer-VIQ | B1 | 44 | 0 | 3 | 0 | 41 | -0.024200 | -0.071723 |
| HUST | BatteryMFormer-VIQ | B0 | 44 | 0 | 9 | 0 | 35 | -0.015593 | -0.069282 |
| HUST | BatteryMFormer-VIQ | B1 | 44 | 0 | 22 | 0 | 22 | -0.004429 | -0.034046 |
| RWTH | CPTransformer-VIQ | B0 | 48 | 0 | 0 | 0 | 48 | -0.153264 | -0.253268 |
| RWTH | CPTransformer-VIQ | B1 | 48 | 0 | 0 | 0 | 48 | -0.197875 | -0.250611 |
| RWTH | BatteryMFormer-VIQ | B0 | 48 | 0 | 0 | 0 | 48 | -0.103813 | -0.168484 |
| RWTH | BatteryMFormer-VIQ | B1 | 48 | 0 | 0 | 0 | 48 | -0.148423 | -0.165827 |
| ISU_ILCC | CPTransformer-VIQ | B0 | 115 | 52 | 23 | 13 | 27 | 0.013481 | 0.013642 |
| ISU_ILCC | CPTransformer-VIQ | B1 | 115 | 50 | 25 | 9 | 31 | 0.011894 | 0.014968 |
| ISU_ILCC | BatteryMFormer-VIQ | B0 | 115 | 59 | 20 | 13 | 23 | 0.015216 | 0.013557 |
| ISU_ILCC | BatteryMFormer-VIQ | B1 | 115 | 63 | 14 | 27 | 11 | 0.013629 | 0.014883 |
| MATR | CPTransformer-VIQ | B0 | 81 | 79 | 2 | 0 | 0 | 0.108959 | 0.126090 |
| MATR | CPTransformer-VIQ | B1 | 81 | 75 | 6 | 0 | 0 | 0.104524 | 0.093575 |
| MATR | BatteryMFormer-VIQ | B0 | 81 | 81 | 0 | 0 | 0 | 0.052180 | 0.104920 |
| MATR | BatteryMFormer-VIQ | B1 | 81 | 78 | 3 | 0 | 0 | 0.047745 | 0.072405 |

## 起点与未来增量：冻结权重诊断

SOURCE_VAL是解释主依据。下表每个context先逐电池再等source，保留合法SOH100且有相同窗口支持的子集；目标端只作历史曝光描述。total MSE恒等于起点平方项、交叉项和增量MSE之和，交叉项可为负；不能把这些项套到MAE或宏RMSE的平方上。

### SOURCE_VAL_PRIMARY

| context | 模型 | 合法电池 | 起点有符号误差 | 起点平方项 | 交叉项 | 增量MSE | 总MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | B0 | 50 | 0.008869 | 0.000267 | -0.000083 | 0.000568 | 0.000751 |
| HUST | B1 | 50 | 0.001231 | 0.000411 | -0.000494 | 0.000892 | 0.000809 |
| HUST | B3 | 50 | -0.006322 | 0.000326 | -0.000298 | 0.000692 | 0.000721 |
| HUST | B4 | 50 | -0.006321 | 0.000326 | -0.000298 | 0.000692 | 0.000721 |
| ISU_ILCC | B0 | 42 | -0.000396 | 0.000058 | -0.000077 | 0.000568 | 0.000549 |
| ISU_ILCC | B1 | 42 | -0.004986 | 0.000125 | -0.000128 | 0.000677 | 0.000675 |
| ISU_ILCC | B3 | 42 | -0.001164 | 0.000126 | -0.000077 | 0.000730 | 0.000779 |
| ISU_ILCC | B4 | 42 | -0.001164 | 0.000126 | -0.000077 | 0.000730 | 0.000779 |
| MATR | B0 | 44 | 0.002879 | 0.000120 | -0.000130 | 0.000582 | 0.000572 |
| MATR | B1 | 44 | 0.005500 | 0.000166 | -0.000013 | 0.000661 | 0.000813 |
| MATR | B3 | 44 | 0.006171 | 0.000168 | -0.000026 | 0.000588 | 0.000730 |
| MATR | B4 | 44 | 0.006171 | 0.000168 | -0.000026 | 0.000588 | 0.000730 |
| RWTH | B0 | 49 | 0.002710 | 0.000188 | -0.000126 | 0.000694 | 0.000756 |
| RWTH | B1 | 49 | 0.005856 | 0.000286 | -0.000139 | 0.000925 | 0.001072 |
| RWTH | B3 | 49 | 0.000478 | 0.000231 | -0.000241 | 0.001011 | 0.001001 |
| RWTH | B4 | 49 | 0.000478 | 0.000231 | -0.000241 | 0.001011 | 0.001001 |

### TARGET_TEST_HISTORICALLY_EXPOSED

| context | 模型 | 合法电池 | 起点有符号误差 | 起点平方项 | 交叉项 | 增量MSE | 总MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | B0 | 44 | -0.114571 | 0.013382 | -0.006290 | 0.003085 | 0.010176 |
| HUST | B1 | 44 | -0.123141 | 0.015405 | 0.000031 | 0.001879 | 0.017316 |
| HUST | B3 | 44 | -0.145191 | 0.021329 | 0.001627 | 0.001734 | 0.024690 |
| HUST | B4 | 44 | -0.145191 | 0.021329 | 0.001627 | 0.001734 | 0.024690 |
| ISU_ILCC | B0 | 130 | 0.044833 | 0.004403 | -0.002683 | 0.016524 | 0.018244 |
| ISU_ILCC | B1 | 130 | 0.035616 | 0.004192 | -0.001965 | 0.010635 | 0.012862 |
| ISU_ILCC | B3 | 130 | 0.043452 | 0.004590 | -0.003483 | 0.019828 | 0.020935 |
| ISU_ILCC | B4 | 130 | 0.043452 | 0.004590 | -0.003483 | 0.019828 | 0.020935 |
| MATR | B0 | 103 | 0.128636 | 0.016786 | 0.004105 | 0.001745 | 0.022636 |
| MATR | B1 | 103 | 0.126650 | 0.016517 | -0.000210 | 0.001225 | 0.017531 |
| MATR | B3 | 103 | 0.106728 | 0.011778 | 0.000850 | 0.001285 | 0.013913 |
| MATR | B4 | 103 | 0.106728 | 0.011778 | 0.000850 | 0.001285 | 0.013913 |
| RWTH | B0 | 48 | 0.070607 | 0.005095 | -0.006243 | 0.002712 | 0.001563 |
| RWTH | B1 | 48 | 0.017850 | 0.000367 | -0.000041 | 0.000073 | 0.000399 |
| RWTH | B3 | 48 | -0.035670 | 0.001333 | -0.000687 | 0.000152 | 0.000798 |
| RWTH | B4 | 48 | -0.035670 | 0.001333 | -0.000687 | 0.000152 | 0.000798 |

### 同一合法子集的起点替换

`LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE`：使用真实标签起点替换学习起点，不进入正式模型表，不是性能上界，也不是A或任何可部署模型。下面仍按context等权汇总，不能当作独立电池总体估计。

| 角色 | 模型 | 窗口 | 支持出现数 | 原MAE | 替换MAE | MAE减小量 | 原MAPE% | 替换MAPE% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SOURCE_VAL_PRIMARY | B0 | full | 185 | 0.016494 | 0.015892 | 0.000602 | 1.867764 | 1.792350 |
| SOURCE_VAL_PRIMARY | B0 | near | 185 | 0.009832 | 0.006022 | 0.003810 | 1.062540 | 0.651555 |
| SOURCE_VAL_PRIMARY | B0 | far1000 | 119 | 0.023210 | 0.025977 | -0.002767 | 2.684948 | 2.985685 |
| SOURCE_VAL_PRIMARY | B1 | full | 185 | 0.018808 | 0.017547 | 0.001261 | 2.125070 | 1.981176 |
| SOURCE_VAL_PRIMARY | B1 | near | 185 | 0.011694 | 0.006193 | 0.005501 | 1.249772 | 0.670754 |
| SOURCE_VAL_PRIMARY | B1 | far1000 | 119 | 0.023775 | 0.025969 | -0.002195 | 2.736682 | 2.984875 |
| SOURCE_VAL_PRIMARY | B3 | full | 185 | 0.018575 | 0.017423 | 0.001152 | 2.087615 | 1.966009 |
| SOURCE_VAL_PRIMARY | B3 | near | 185 | 0.011439 | 0.006277 | 0.005162 | 1.214706 | 0.680922 |
| SOURCE_VAL_PRIMARY | B3 | far1000 | 119 | 0.024554 | 0.025343 | -0.000788 | 2.818066 | 2.908696 |
| SOURCE_VAL_PRIMARY | B4 | full | 185 | 0.018575 | 0.017423 | 0.001152 | 2.087614 | 1.966009 |
| SOURCE_VAL_PRIMARY | B4 | near | 185 | 0.011439 | 0.006277 | 0.005162 | 1.214700 | 0.680922 |
| SOURCE_VAL_PRIMARY | B4 | far1000 | 119 | 0.024554 | 0.025343 | -0.000788 | 2.818065 | 2.908698 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B0 | full | 325 | 0.092311 | 0.043660 | 0.048650 | 9.937202 | 4.959718 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B0 | near | 325 | 0.092975 | 0.005894 | 0.087081 | 9.489736 | 0.616237 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B0 | far1000 | 279 | 0.095021 | 0.050471 | 0.044550 | 10.321251 | 5.840685 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B1 | full | 325 | 0.089028 | 0.032336 | 0.056692 | 9.474057 | 3.558914 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B1 | near | 325 | 0.083012 | 0.006487 | 0.076526 | 8.330228 | 0.665198 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B1 | far1000 | 279 | 0.096629 | 0.040320 | 0.056309 | 10.342950 | 4.423332 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B3 | full | 325 | 0.097904 | 0.035902 | 0.062002 | 10.436960 | 3.962460 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B3 | near | 325 | 0.086844 | 0.006442 | 0.080403 | 8.686241 | 0.659835 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B3 | far1000 | 279 | 0.102807 | 0.041839 | 0.060969 | 10.960272 | 4.586199 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B4 | full | 325 | 0.097904 | 0.035902 | 0.062002 | 10.436961 | 3.962463 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B4 | near | 325 | 0.086844 | 0.006442 | 0.080403 | 8.686249 | 0.659836 |
| TARGET_TEST_HISTORICALLY_EXPOSED | B4 | far1000 | 279 | 0.102807 | 0.041839 | 0.060969 | 10.960271 | 4.586204 |

原预测主表没有删除起点不支持电池。原anchor诊断新前向数0、新训练更新0；所有逐电池分解与标签干预留在私有目录。

## EPO二阶通路：实际数值与冻结移除

以下是实测范数，不设新的放大系数、阈值或选模门槛。token/head观测不能充当独立电池。G初始std=.02只提供尺度线索，训练后实值见表。

| context | 角色 | 量 | 观测数 | 均值 | 中位 | 95分位 | 最大 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | MODEL_PARAMETERS | INITIAL_G_frobenius_per_head_signal | 12 | 0.073489 | 0.068483 | 0.113352 | 0.123884 |
| HUST | MODEL_PARAMETERS | TRAINED_G_frobenius_per_head_signal | 12 | 0.096041 | 0.094155 | 0.154599 | 0.191274 |
| HUST | SOURCE_TRAIN | D_times_x_bypass_L2_per_supported_token_head | 5809860 | 0.875465 | 0.878724 | 0.910487 | 0.926952 |
| HUST | SOURCE_TRAIN | Omega1_frobenius_per_supported_token_head | 5809860 | 0.024665 | 0.020700 | 0.056531 | 0.134458 |
| HUST | SOURCE_TRAIN | Omega2_frobenius_per_supported_token_head | 5809860 | 9.735e-06 | 4.121e-07 | 0.000045 | 0.002685 |
| HUST | SOURCE_TRAIN | readout_state_term_L2_per_supported_token_head | 5809860 | 0.057335 | 0.028635 | 0.207367 | 0.445981 |
| HUST | SOURCE_TRAIN | transition_full_minus_no_area_frobenius_per_supported_token_head | 5809860 | 8.779e-06 | 3.936e-07 | 0.000041 | 0.002103 |
| HUST | SOURCE_VAL_PRIMARY | D_times_x_bypass_L2_per_supported_token_head | 629152 | 0.875621 | 0.879163 | 0.910595 | 0.923762 |
| HUST | SOURCE_VAL_PRIMARY | Omega1_frobenius_per_supported_token_head | 629152 | 0.024874 | 0.020787 | 0.056124 | 0.107281 |
| HUST | SOURCE_VAL_PRIMARY | Omega2_frobenius_per_supported_token_head | 629152 | 9.426e-06 | 4.528e-07 | 0.000045 | 0.001441 |
| HUST | SOURCE_VAL_PRIMARY | readout_state_term_L2_per_supported_token_head | 629152 | 0.058513 | 0.030400 | 0.203635 | 0.443333 |
| HUST | SOURCE_VAL_PRIMARY | transition_full_minus_no_area_frobenius_per_supported_token_head | 629152 | 8.523e-06 | 4.311e-07 | 0.000041 | 0.001236 |
| RWTH | MODEL_PARAMETERS | INITIAL_G_frobenius_per_head_signal | 12 | 0.073489 | 0.068483 | 0.113352 | 0.123884 |
| RWTH | MODEL_PARAMETERS | TRAINED_G_frobenius_per_head_signal | 12 | 0.099516 | 0.098016 | 0.140339 | 0.145225 |
| RWTH | SOURCE_TRAIN | D_times_x_bypass_L2_per_supported_token_head | 5773860 | 0.872206 | 0.879865 | 0.907150 | 0.925231 |
| RWTH | SOURCE_TRAIN | Omega1_frobenius_per_supported_token_head | 5773860 | 0.025610 | 0.020693 | 0.057520 | 0.174699 |
| RWTH | SOURCE_TRAIN | Omega2_frobenius_per_supported_token_head | 5773860 | 0.000010 | 3.700e-07 | 0.000054 | 0.002287 |
| RWTH | SOURCE_TRAIN | readout_state_term_L2_per_supported_token_head | 5773860 | 0.088328 | 0.042162 | 0.324088 | 0.508109 |
| RWTH | SOURCE_TRAIN | transition_full_minus_no_area_frobenius_per_supported_token_head | 5773860 | 9.376e-06 | 3.554e-07 | 0.000049 | 0.001781 |
| RWTH | SOURCE_VAL_PRIMARY | D_times_x_bypass_L2_per_supported_token_head | 617152 | 0.872252 | 0.880086 | 0.906669 | 0.925455 |
| RWTH | SOURCE_VAL_PRIMARY | Omega1_frobenius_per_supported_token_head | 617152 | 0.025775 | 0.020550 | 0.057414 | 0.138315 |
| RWTH | SOURCE_VAL_PRIMARY | Omega2_frobenius_per_supported_token_head | 617152 | 0.000011 | 3.961e-07 | 0.000055 | 0.001206 |
| RWTH | SOURCE_VAL_PRIMARY | readout_state_term_L2_per_supported_token_head | 617152 | 0.089522 | 0.043189 | 0.321884 | 0.483591 |
| RWTH | SOURCE_VAL_PRIMARY | transition_full_minus_no_area_frobenius_per_supported_token_head | 617152 | 9.452e-06 | 3.807e-07 | 0.000051 | 0.001039 |
| ISU_ILCC | MODEL_PARAMETERS | INITIAL_G_frobenius_per_head_signal | 12 | 0.073489 | 0.068483 | 0.113352 | 0.123884 |
| ISU_ILCC | MODEL_PARAMETERS | TRAINED_G_frobenius_per_head_signal | 12 | 0.110256 | 0.104400 | 0.175136 | 0.184679 |
| ISU_ILCC | SOURCE_TRAIN | D_times_x_bypass_L2_per_supported_token_head | 4753656 | 0.868115 | 0.872902 | 0.914265 | 0.935755 |
| ISU_ILCC | SOURCE_TRAIN | Omega1_frobenius_per_supported_token_head | 4753656 | 0.034316 | 0.030934 | 0.068410 | 0.191617 |
| ISU_ILCC | SOURCE_TRAIN | Omega2_frobenius_per_supported_token_head | 4753656 | 0.000017 | 1.840e-06 | 0.000088 | 0.002767 |
| ISU_ILCC | SOURCE_TRAIN | readout_state_term_L2_per_supported_token_head | 4753656 | 0.100788 | 0.071678 | 0.295121 | 0.411201 |
| ISU_ILCC | SOURCE_TRAIN | transition_full_minus_no_area_frobenius_per_supported_token_head | 4753656 | 0.000016 | 1.749e-06 | 0.000081 | 0.002443 |
| ISU_ILCC | SOURCE_VAL_PRIMARY | D_times_x_bypass_L2_per_supported_token_head | 509140 | 0.868047 | 0.872721 | 0.914234 | 0.929322 |
| ISU_ILCC | SOURCE_VAL_PRIMARY | Omega1_frobenius_per_supported_token_head | 509140 | 0.034439 | 0.031085 | 0.068949 | 0.152708 |
| ISU_ILCC | SOURCE_VAL_PRIMARY | Omega2_frobenius_per_supported_token_head | 509140 | 0.000017 | 1.847e-06 | 0.000084 | 0.001550 |
| ISU_ILCC | SOURCE_VAL_PRIMARY | readout_state_term_L2_per_supported_token_head | 509140 | 0.098934 | 0.071041 | 0.286892 | 0.400830 |
| ISU_ILCC | SOURCE_VAL_PRIMARY | transition_full_minus_no_area_frobenius_per_supported_token_head | 509140 | 0.000015 | 1.756e-06 | 0.000077 | 0.001442 |
| MATR | MODEL_PARAMETERS | INITIAL_G_frobenius_per_head_signal | 12 | 0.073489 | 0.068483 | 0.113352 | 0.123884 |
| MATR | MODEL_PARAMETERS | TRAINED_G_frobenius_per_head_signal | 12 | 0.109369 | 0.108626 | 0.165112 | 0.194746 |
| MATR | SOURCE_TRAIN | D_times_x_bypass_L2_per_supported_token_head | 5139312 | 0.870419 | 0.872778 | 0.905599 | 0.926382 |
| MATR | SOURCE_TRAIN | Omega1_frobenius_per_supported_token_head | 5139312 | 0.030469 | 0.027121 | 0.064605 | 0.143600 |
| MATR | SOURCE_TRAIN | Omega2_frobenius_per_supported_token_head | 5139312 | 0.000010 | 8.720e-07 | 0.000048 | 0.000847 |
| MATR | SOURCE_TRAIN | readout_state_term_L2_per_supported_token_head | 5139312 | 0.085423 | 0.049881 | 0.276702 | 0.414065 |
| MATR | SOURCE_TRAIN | transition_full_minus_no_area_frobenius_per_supported_token_head | 5139312 | 8.989e-06 | 8.173e-07 | 0.000041 | 0.000729 |
| MATR | SOURCE_VAL_PRIMARY | D_times_x_bypass_L2_per_supported_token_head | 553488 | 0.870501 | 0.872748 | 0.905658 | 0.923207 |
| MATR | SOURCE_VAL_PRIMARY | Omega1_frobenius_per_supported_token_head | 553488 | 0.031094 | 0.027627 | 0.065151 | 0.122236 |
| MATR | SOURCE_VAL_PRIMARY | Omega2_frobenius_per_supported_token_head | 553488 | 0.000011 | 9.563e-07 | 0.000048 | 0.000869 |
| MATR | SOURCE_VAL_PRIMARY | readout_state_term_L2_per_supported_token_head | 553488 | 0.087326 | 0.051623 | 0.282295 | 0.409382 |
| MATR | SOURCE_VAL_PRIMARY | transition_full_minus_no_area_frobenius_per_supported_token_head | 553488 | 9.509e-06 | 8.930e-07 | 0.000042 | 0.000722 |

| context | 窗口 | 原MAPE% | 关闭面积MAPE% | MAPE减小量 | 原MAE | 关闭面积MAE | MAE减小量 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HUST | full | 2.099322 | 2.099322 | 2.868e-08 | 0.018621 | 0.018621 | 5.717e-14 |
| HUST | near | 1.485235 | 1.485235 | -5.535e-07 | 0.013890 | 0.013890 | -5.319e-09 |
| HUST | far1000 | 2.776847 | 2.776848 | -8.352e-07 | 0.023787 | 0.023787 | -7.536e-09 |
| RWTH | full | 2.335413 | 2.335413 | -2.415e-08 | 0.020853 | 0.020853 | -2.871e-10 |
| RWTH | near | 1.184453 | 1.184453 | -5.000e-08 | 0.011309 | 0.011309 | -5.438e-10 |
| RWTH | far1000 | 3.297875 | 3.297876 | -4.613e-07 | 0.028856 | 0.028856 | -4.017e-09 |
| ISU_ILCC | full | 2.052669 | 2.052669 | -1.954e-07 | 0.018244 | 0.018244 | -2.017e-09 |
| ISU_ILCC | near | 1.081802 | 1.081802 | -3.467e-07 | 0.010189 | 0.010189 | -3.126e-09 |
| ISU_ILCC | far1000 | 2.844068 | 2.844066 | 2.383e-06 | 0.024870 | 0.024870 | 1.942e-08 |
| MATR | full | 1.990282 | 1.990282 | 1.803e-07 | 0.017721 | 0.017721 | 1.650e-09 |
| MATR | near | 1.119800 | 1.119799 | 8.757e-07 | 0.010525 | 0.010525 | 8.684e-09 |
| MATR | far1000 | 2.487898 | 2.487898 | -6.174e-08 | 0.021777 | 0.021777 | -4.380e-10 |

冻结B3关闭Omega2且保留完整面积输入，仅表示该selected权重的使用敏感性；重新训练的B4是学习算法对照，二者不能互相替代。转移指数差与FP32实现误差的对照均保留在EPO_ACTIVATION_SUMMARY.csv，不能把接近数值精度的变化当作有效机制。旧EPO不晋级决定不变。

## 强基线之间的共存误差与可作出的结论

COMMON_ERROR_PROFILE.csv在相同角色、context、来源和窗口中并列B0/B1与两个强基线的有符号偏差、水平MSE、去均值残余MSE。它报告实际共存模式；有符号全程偏差本身不能确定起点原因。PAIRED_CELL_GAINS.csv保留全部固定比较的逐来源、支持数和改善比例；不只列均值胜者。

- SOURCE_VAL_PRIMARY：CPTransformer-VIQ相对B0，四context平均MAPE减小-0.370762个百分点，native MAE减小-0.003450，0/4个context宏MAPE改善；逐电池改善82/191次出现（源验证重复ID不能当独立电池）。
- SOURCE_VAL_PRIMARY：CPTransformer-VIQ相对B1，四context平均MAPE减小-0.113313个百分点，native MAE减小-0.001142，2/4个context宏MAPE改善；逐电池改善94/191次出现（源验证重复ID不能当独立电池）。
- SOURCE_VAL_PRIMARY：BatteryMFormer-VIQ相对B0，四context平均MAPE减小-0.348675个百分点，native MAE减小-0.003164，0/4个context宏MAPE改善；逐电池改善65/191次出现（源验证重复ID不能当独立电池）。
- SOURCE_VAL_PRIMARY：BatteryMFormer-VIQ相对B1，四context平均MAPE减小-0.091227个百分点，native MAE减小-0.000856，1/4个context宏MAPE改善；逐电池改善83/191次出现（源验证重复ID不能当独立电池）。
- TARGET_TEST_HISTORICALLY_EXPOSED：CPTransformer-VIQ相对B0，四context平均MAPE减小-3.726284个百分点，native MAE减小-0.031713，2/4个context宏MAPE改善；逐电池改善210/337次出现（源验证重复ID不能当独立电池）。
- TARGET_TEST_HISTORICALLY_EXPOSED：CPTransformer-VIQ相对B1，四context平均MAPE减小-4.170157个百分点，native MAE减小-0.034823，2/4个context宏MAPE改善；逐电池改善210/337次出现（源验证重复ID不能当独立电池）。
- TARGET_TEST_HISTORICALLY_EXPOSED：BatteryMFormer-VIQ相对B0，四context平均MAPE减小-1.856091个百分点，native MAE减小-0.015601，2/4个context宏MAPE改善；逐电池改善221/337次出现（源验证重复ID不能当独立电池）。
- TARGET_TEST_HISTORICALLY_EXPOSED：BatteryMFormer-VIQ相对B1，四context平均MAPE减小-2.299964个百分点，native MAE减小-0.018711，2/4个context宏MAPE改善；逐电池改善233/337次出现（源验证重复ID不能当独立电池）。

可以写：当前明确VIQ信息合同下两种成熟基线适配的实际效应、域间反例、近远端代价；冻结起点误差与增量误差恒等分解；实际EPO通路和冻结移除敏感性。不能写：真实物理退化状态已恢复、起点是唯一问题、oracle为可部署上界、普通Mamba内部递推必要性已经成立、独立盲测普遍泛化或已达到CCF B/A录用标准。

优势是用有限8次新增训练补齐原本缺失的强对照，来源/信息/评分支持保持不变。风险是单seed、历史开发曝光、强基线额外source辅助与参数/优化预算不匹配，以及原大Direct Head仅固定query受主监督。数值和执行结论置信度高；一般机制归因与未见来源泛化的置信度有限，不给没有统计依据的成功概率。

## 主要后续研究决定

**本轮到此结束，保留原EPO不晋级并停止自动新架构搜索。** 下一研究立项只能由本轮源验证的具体共存误差支持：起点替换后仍有增量误差，应分别保留起点与未来映射两个解释；若强基线已解决某类Mamba错误，应优先审查其实际信息流，而不是追加EPO算子。当前结果不自动授权增加模型、种子或物理损失。

独立复算17024项通过，最大数值差0.000000。原始数据、checkpoint、逐电池预测/标签/mask和重算明细仅保存在本地；远端仅共享代码、配置、测试、聚合表和中文报告。
