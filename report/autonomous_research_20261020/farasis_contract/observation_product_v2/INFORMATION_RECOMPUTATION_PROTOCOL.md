# 容量观测V2独立评分复算

本实现只适用于后继provided_capacity_observation_information_v2和farasis_capacity_observation_information_v2。原未执行的192次计划及原复算器保留；本复算不改变旧STOP或首版技术FAILED。除命名空间和身份绑定外，数学定义与事前容差继承如下。尚未执行真实复算或拟合。

# 已冻结信息预测的独立评分复算

登记日期2026-10-21。只授权实现和纯人工测试；真实verify必须由根审查并冻结后执行。它不追加拟合、不调用模型，不改变原评分或晋级规则。

程序仅stdlib与NumPy，不导入原core/runner/model，不反序列化joblib，不打开Arrow/原始文件。全部12份预测/DONE/公开收据、发布barrier和根PUBLICATION_ATTESTATION、私有SCORE_DONE及公开INFORMATION_RESULTS均存在后，先核原公私信息锁、DIRECT_GRIDS、12 FINAL_GRIDS、全部32 TARGETS的SHA以及发布/结果身份。屏障不齐不得解码任何TARGETS或预测数组。其他模型制品仅绑定原DONE/公开收据中的SHA，不加载模型或声称重新验证其数值。

固定网格0..365日。按绑定原query_support并独立复核其有限正目标/唯一编号/日历范围规则，评分严格0<h<=365；用手写floor/ceil日格点线性插值，不用np.interp。分full、near(0<h<=30)、middle(30<h<=90)、far(90<h<=365)。每电池计算MAE、MAPE%、MSE、bias及bias²和去均值残差MSE；电池均值后原组等权，RMSE为等组MSE开方。shape仅限该窗口至少两个不同未来坐标的电池。

重算公开summary的overall、fold、类型、匿名原组及shape分解，完整保留0和None差别。配对增益采用相同电池/支持，先电池MAE差再原组均值；改善比例按电池严格改善计。固定预测CI：原组为重采样单位，电池始终配对，seed2024、10000次等组重采样，2.5/97.5线性分位点。它不是训练不确定性或独立外部泛化区间。

数值容差预先固定abs=1e-10、rel=1e-9，即abs差不超过abs+rel*max(|两值|)；整数支持数、字典结构、字符串及None必须精确一致。报告所有summary及配对字段比较数量、最大绝对/相对差和匿名差异路径，不用复算结果修改原模型或原分数。

真实verify采用独立排他CLAIM，失败留下凭据，不自动重试。公开INFORMATION_RECOMPUTATION.json绑定验证器/协议/测试/人工验收SHA以及原信息锁、发布barrier/attestation、SCORE_DONE/结果、全部32TARGETS和12预测/DONE/收据SHA。逐电池复算仅私有。公开不出现真实组/电池标识、时间、标签或私人路径。优势是用独立实现发现评分/聚合错误；限制是同一冻结预测和标签的数值复核，不提供新科学证据。
