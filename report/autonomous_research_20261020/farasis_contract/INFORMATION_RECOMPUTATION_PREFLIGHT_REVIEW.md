# 独立评分复算器：只读人工验收

日期：2026-10-21。**PASS，限实现/纯人工验收；没有运行真实verify，没有读取真实预测或TARGETS。** 新增fit、模型forward、scaler拟合、优化器更新及Git操作均为0。

|文件|SHA256|
|---|---|
|`verify_farasis_capacity_information_results.py`|`94c6b3742e22b51b3d5f00698ae5c7cc4d433ada1d8186d3267afc53e0e2c76a`|
|`test_farasis_capacity_information_recomputation.py`|`9b62af0d405b5612f6e7735cdead53e201e60625462e0fe996ed1785e3cde923`|
|`INFORMATION_RECOMPUTATION_PROTOCOL.md`|`a45daee3c4774615bf4b9fece18bde2eb58202267c4148ce02bbe7844b17078f`|
|`INFORMATION_RECOMPUTATION_ACCEPTANCE.json`|`56faf4188a3c5770b74ee8e691b6bd340ed79388b42b35be59f28f660c67d5db`|

独立执行既有11项人工测试：**11/11 PASS，0.20秒**。没有扩展测试集合或运行真实缓存复算。

## 核查结论

- 只导入stdlib/NumPy，不导入原core/runner/model、joblib、Arrow或sklearn，也不使用原`np.interp`评分路径。全部12预测/DONE/公开收据、发布barrier/attestation、SCORE_DONE与公开结果必须先存在，再核信息锁、直接函数及12预测、全部32TARGETS的不透明SHA；身份检查完成前不加载预测数组或解码目标JSON。
- 插值独立采用floor/ceil日格点；手算案例及0/365边界通过。独立复核原query_support的有限正容量、唯一标志及日历范围，实际评分严格`0<h<=365`，窗口30/90边界与最终runner一致。
- 每电池先算MAE、MAPE、MSE及bias；再组内电池平均、原组等权，RMSE为该等组MSE开方。未按点数或电池总数做错误微平均。level/residual在各窗口内独立去均值，至少两不同未来坐标才赋shape支持。
- full/fold/类型/匿名原组/shape的公开summary结构，以及五个固定比较的窗口配对统计，均独立重建。三项shape元数据由复算器自行生成：`centering_scope=each_cell_within_this_window`、`full_curve_bias_not_reused=true`、`window_decompositions_are_not_additive=true`，与最终runner精确同名。
- 配对增益是对照MAE减新组MAE，改善比例按电池；按原组抽样、保留组内配对，seed2024、10000次。分位数以排序后手写线性插值计算，未复用原core的quantile评分函数。
- 浮点容差为`abs差<=1e-10+1e-9*max(abs两值)`。整数支持数同时要求精确类型与值相同；None、布尔、字符串及字典/list结构精确比较，不能以容差把0支持与微小非零或None混为一谈。
- 有效前置检查后建立排他CLAIM；实际复算失败留凭据，不自动重试。输出只保存新复算文件，不改原预测、分数、模型或阈值。公开差异路径使用已公开字段/匿名组名，逐电池数据只保留私有。

**范围限制：**此版本独立生成逐电池指标，但逐项比较对象是公开`summary`和`paired_comparisons`；未逐项对照旧私有逐电池表、重算qualification晋级逻辑、训练账本或模型forward，也不重新认证数据合同。其他模型制品只沿用原DONE/公开收据的SHA绑定。真实PASS若得到，只支持这套冻结预测/目标的数值一致性，不提供新的预测效果、独立泛化或创新证据。

优势是用第二实现覆盖插值、层级权重、窗口分解及配对统计，并把支持结构与浮点误差分开。风险是复用同一冻结预测和目标，且固定预测bootstrap不包含重新训练/选模不确定性。工程与公式审查置信度高，真实数值一致性尚待获准后的实际复算。
