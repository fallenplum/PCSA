# EIS强基线执行器：锁前静态复核

2026-10-21。**结论：所审当前版本未发现尚未解决的静态阻断，可以进入既定验收与冻结。** 本次阅读runner、metrics、其人工测试源码，以及所调用的features/training实现和协议；没有执行测试、拟合、forward、评分或Git操作，没有读取真实产品/原ZIP。不是独立运行验收或结果复算。

## 执行与统计边界

- 清单为24最终单元、108拟合：Ridge42、ET30、MLP36，其中84 inner、24 final。每单元用外层非留出的16cell；两次inner各8fit/8validation。候选按两次等规模macro-cell MAE平均选择，同值取先登记候选；MLP最终epoch为两次inner最优epoch中位数向上取整，不用外层留出标签。训练与恢复重放使用fit/validation输入，不提前生成OOF。
- `evaluate`先要求全部单元完成，再核24公共回执与私有DONE、108个fit列表/独立DONE、scaler、checkpoint manifest、权重和metadata，之后才调用留出模型。环境和两个MLP初值哈希须与准备锁一致，公共PREPARE也绑定该锁。独占目录/CLAIM和失败记录不允许原位自动重试。
- 留出推理使用不读取target值或mask的`prediction_rows`，截至h的实测操作前缀决定可构造性。输出恢复为anchor加35倍残差，只加一次锚点。**整份既有PRODUCT会被加载，其中包括留出标签；保证的是特征、统计和选模函数不使用这些标签，不是磁盘或内存层面的标签隔离。**
- MAE先在每cell有效槽内平均，再24cell等权；MLP种子先逐cell平均风险，RMSE由平均MSE开根，level/residual也逐seed分解后平均，不构造预测ensemble。每窗独立去均值，MSE分解不能解释为MAE可加或因果归因。bootstrap固定8个channel簇、20,000次、seed2024，保留各组三cell配对。

## 已修复问题与门槛完整性

本次提出的制品哈希核验、三倍率层键集合完整性、固定窗支持不足及空h风险处理，已在磁盘版本修正。三层必须同时存在；缺层拒绝执行。固定窗某cell无支持时主配对记INCONCLUSIVE，名册不变；无支持的h风险为null。门保留ET唯一主pair、full/far CI下界正、far至少13/24严格改善、胜全部强H族，以及每个固定倍率层8cell/4channel及非负增量要求，不能用其它family救失败门。已知失败项可产生STOP，未判定项保留其INCONCLUSIVE信息。

公共输出只有聚合指标、匿名channel/前缀支持分组、环境、参数、计数和hash；逐cell身份、标签、特征、scaler、权重、路径及详细异常留在私有目录。此结论是静态字段审查，不替代实际发布前隐私清单。

**优势：** 完整历史强控制、统一OOF和预定风险门使阴性结果可解释。**风险：** 小样本8簇开发、每fold包含相同channel、事后实测未来电流代理、实际容量与倍率耦合及模型族依赖仍然存在。通过也只支持此离线合同的条件预测价值，不支持在线部署、内在健康因果、新颖机制或CCF级成果。静态执行边界置信度高；尚未执行的108拟合和数值一致性不作完成判断。

所审身份：runner SHA256 `284de3d760ce72213aaa1194936d10aba36e92b126ac65e12dd629f87ffce670`；metrics `7febf91bb6179511e53972a661aa944ed5b54fe90b46f5e5aba420310aa11a8e`；正式协议 `c7a1ed7b3865fb005c6a30faff798b6fb6e33259fc6b1e33a8774a1b12f30ebe`。后续代码变更须另核身份，不据本报告自动增加矩阵。
