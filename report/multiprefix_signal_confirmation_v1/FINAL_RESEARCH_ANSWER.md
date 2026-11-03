# 多前缀正信号：完整复验与普通pooled匹配确认

**执行状态：20次新增训练、28个复用单元、48个核心评价单元完整交付。**

## 主要决定

保留有范围的多前缀信号；注册实用性条件尚未全部满足，先保留风险与适用范围，不宣称普遍机制。

本轮仅检验注册多前缀训练方案的总效应，不能单独归因于mask增强、更多计算或历史起点标签。硬共享NO-GO原结论保留；没有新共享、fixedgain/r64组合、EPO/Carry/QSR或新增seed。

## 三种子主结果

|方法|队列|域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|
|---|---|---:|---:|---:|---:|
|P-SINGLE|source|1.998435|0.017690|0.022539|1.982455|
|P-SINGLE|target|9.744225|0.090672|0.095965|10.951842|
|O-SINGLE|source|1.942997|0.017306|0.022075|1.943078|
|O-SINGLE|target|9.773476|0.091022|0.095970|10.843714|
|O-MULTI|source|1.863716|0.016580|0.021490|1.897744|
|O-MULTI|target|9.324600|0.086857|0.091401|10.549128|
|P-MULTI|source|1.855759|0.016462|0.021304|1.871130|
|P-MULTI|target|9.626285|0.089642|0.095157|10.753833|

MAPE为四域等权的逐电池误差，RMSE先逐电池计算再平均。source先在context内按来源等权。电池等权是并列敏感性，没有替换主权重。所有结果为同电池种子风险平均，不是预测集成。

## 多前缀收益是否复现

G_O分类：**REGISTERED_PRACTICAL_CRITERIA_MET**。两个新增seed均MAPE/MAE正向：True。
G_P分类：**AVERAGE_GAIN_WITH_RISK_OR_REPRODUCIBILITY_LIMITS**。两个新增seed均MAPE/MAE正向：True。

G_O：MAPE增益0.448876个百分点，97.5%区间[0.382733,0.516438]；native MAE增益0.004165，区间[0.003553,0.004794]。
各seed：42：MAPE +0.252178，MAE +0.002651；3407：MAPE +0.424215，MAE +0.003691；2024：MAPE +0.670237，MAE +0.006152。
各域：HUST：MAPE +0.478954，MAE +0.004792，MAPE改善35/44；RWTH：MAPE +0.860238，MAE +0.007454，MAPE改善45/48；ISU_ILCC：MAPE -0.258722，MAE -0.002293，MAPE改善33/142；MATR：MAPE +0.715036，MAE +0.006706，MAPE改善101/103。
注册实用性条件：{'relative_MAPE_at_least2pct': True, 'native_MAE_gain_at_least0005': True, 'all_three_seed_directions_positive': True, 'at_least_three_domains_MAPE_positive': True, 'no_domain_MAPE_degradation_over5pct': True, 'same_cell_domain_equal_window_safety': True}。

G_P：MAPE增益0.117939个百分点，97.5%区间[0.058948,0.180015]；native MAE增益0.001029，区间[0.000493,0.001595]。
各seed：42：MAPE +0.021492，MAE +0.000326；3407：MAPE +0.230119，MAE +0.002384；2024：MAPE +0.102207，MAE +0.000377。
各域：HUST：MAPE -0.090831，MAE -0.000827，MAPE改善16/44；RWTH：MAPE +0.011159，MAE +0.000008，MAPE改善28/48；ISU_ILCC：MAPE +0.343410，MAE +0.003057，MAPE改善67/142；MATR：MAPE +0.208019，MAE +0.001879，MAPE改善70/103。
注册实用性条件：{'relative_MAPE_at_least2pct': False, 'native_MAE_gain_at_least0005': True, 'all_three_seed_directions_positive': True, 'at_least_three_domains_MAPE_positive': True, 'no_domain_MAPE_degradation_over5pct': True, 'same_cell_domain_equal_window_safety': True}。

OBSERVER_INCREMENT：MAPE增益0.301685个百分点，95.0%区间[0.247636,0.357078]；native MAE增益0.002785，区间[0.002285,0.003297]。
各seed：42：MAPE +0.340799，MAE +0.003469；3407：MAPE +0.219056，MAE +0.001631；2024：MAPE +0.345201，MAE +0.003256。
各域：HUST：MAPE -0.208520，MAE -0.001892，MAPE改善15/44；RWTH：MAPE +0.998782，MAE +0.008915，MAPE改善48/48；ISU_ILCC：MAPE -0.325092，MAE -0.002853，MAPE改善23/142；MATR：MAPE +0.741572，MAE +0.006971，MAPE改善92/103。
注册实用性条件：{'relative_MAPE_at_least2pct': True, 'native_MAE_gain_at_least0005': True, 'all_three_seed_directions_positive': True, 'at_least_three_domains_MAPE_positive': False, 'no_domain_MAPE_degradation_over5pct': True, 'same_cell_domain_equal_window_safety': True}。

## 发现seed与新增seed分列

|组别|方法|队列|MAPE %|native MAE|
|---|---|---|---:|---:|
|DISCOVERY_42|P-SINGLE|source|1.953202|0.017276|
|DISCOVERY_42|P-SINGLE|target|9.400369|0.087803|
|DISCOVERY_42|O-SINGLE|source|2.004013|0.017800|
|DISCOVERY_42|O-SINGLE|target|9.290256|0.086659|
|DISCOVERY_42|O-MULTI|source|1.867410|0.016593|
|DISCOVERY_42|O-MULTI|target|9.038078|0.084008|
|DISCOVERY_42|P-MULTI|source|1.761581|0.015650|
|DISCOVERY_42|P-MULTI|target|9.378877|0.087477|
|NEW_CONFIRMATION|P-SINGLE|source|2.021052|0.017897|
|NEW_CONFIRMATION|P-SINGLE|target|9.916152|0.092106|
|NEW_CONFIRMATION|O-SINGLE|source|1.912489|0.017058|
|NEW_CONFIRMATION|O-SINGLE|target|10.015087|0.093203|
|NEW_CONFIRMATION|O-MULTI|source|1.861869|0.016573|
|NEW_CONFIRMATION|O-MULTI|target|9.467861|0.088281|
|NEW_CONFIRMATION|P-MULTI|source|1.902848|0.016867|
|NEW_CONFIRMATION|P-MULTI|target|9.749989|0.090725|

seed42是已用于发现的开发信号；3407/2024是新增训练随机种子，仍使用原历史曝光电池。P-SINGLE seed42历史训练环境与本轮不同，即使已核验初始化/权重/存档，也不能声称跨环境训练逐位一致。新增两seed单独列出，但不挑掉不利的seed42来替换三种子主表。

## 同训练的普通pooled与强参考

观测器同训练增量分类：**AVERAGE_GAIN_WITH_RISK_OR_REPRODUCIBILITY_LIMITS**。P-MULTI仅增加无参数cutoff接口；实际n映射到旧模型内部n+100−K，标签索引、128个实际query及评分支持未移动。
既有C-MS/CP/BMF仅为同合同历史竞争力参考，没有新增其训练或重新挑选其checkpoint。BMF有dense recovery/alignment额外源监督，强方法比较不是等标签访问或等容量结构消融。

|历史参考|队列|MAPE %|native MAE|电池等权MAPE %|
|---|---|---:|---:|---:|
|C-MS|source|1.869520|0.016673|1.891103|
|C-MS|target|9.689918|0.090088|10.917937|
|CPTransformer-VIQ-FAIR|source|2.221366|0.019714|2.254160|
|CPTransformer-VIQ-FAIR|target|12.606833|0.115375|9.630890|
|BatteryMFormer-VIQ-FAIR|source|1.937488|0.017188|2.034529|
|BatteryMFormer-VIQ-FAIR|target|10.265203|0.095201|8.935622|

## 域风险、窗口与必要分析

所有每域/每seed、逐电池改善、四次删域、近101–200/中201–500/远501–1000/尾段与支持数均并列保留在PER_DOMAIN、PER_SEED、PAIRED_CELL_GAINS、DOMAIN_REMOVAL_SENSITIVITY、NEAR_FAR_SAME_CELL和WINDOW_RESULTS。没有按来源路由、删电池或选更有利的主权重。空窗口记N/A。
同电池近远交集只比较两端均有真实支持的电池，其支持数不冒充全队列。5%窗口安全标准沿用先在每域交集计算、再域等权的近远端汇总，同时逐域窗口风险全部保留。水平MSE是整条合法轨迹平均有符号误差的平方，不是起点误差的独立归因；去均值残余与水平的分解见PER_DOMAIN/WINDOW_RESULTS，不能从宏RMSE平方倒推。
新增selected仅在source-validation记录K40/60/80相对K100的预测变化及O-MULTI的theta_h/theta_f来源内变化。原始预测与theta保存在私有cutoff_analysis；公开仅汇总。不强制两生成器相等，不追加theta置换、mask搜索或按target选图。

## 统计、合同和成本边界

两个主要对比各97.5%配对bootstrap区间，固定四域内重采样提供电池10000次、先平均种子风险；次要观测器增量及交互95%区间为探索性。source未将191次出现当独立样本做区间；其来源仅56个提供ID。区间条件于这四个历史曝光域与训练方案，不代表全部未知来源或训练随机性。
输入仍为最早100条provided records的VIQ与point_mask；无真实SOH100或其它部署元数据。已知上游静态额定容量mask限制保留。latent theta不具有已识别的化学机制标签，多前缀训练和观测器均有文献先例，不能以本轮结果宣称原创算法或物理辨识。
实际成功更新74200，上限80000；尝试74200，AMP跳过0。20条均按source K100点加权native MAPE选模，全部选模封存后才统一评分target。
TRAINING_LEDGER与SUPERVISION_AND_CUTOFF_COST分别记录成功/尝试更新、输入呈现、各cutoff调用与合法label访问次数。重复标签访问次数不是新独立标签数。多前缀增加一次前后向，同更新上限不是同FLOPs；training_seconds为含CPU工作的训练段墙时，cuda_event_seconds为前后向与clip区间的CUDA event跨度，含主机队列空隙及共享GPU争用，两者均不冒充独占SM运行时间或算法速度基准。
完整selected/resume/optimizer/RNG、训练记录、预测/标签/mask、scaler及身份索引保存在本地私有工件；公开只有代码、配置、哈希与聚合。复用存档以SHA核验并独立复算，不把跨环境近似输出当逐位一致。

优势：同输入、同监督的pooled多前缀对照；全部三seed与不利来源保留；执行与科学判断分开。风险：旧开发曝光、有限四域、seed42发现偏差、历史环境限制，以及额外监督/计算与增强尚未拆分。
本轮完成后停止，不自动新增seed、替换骨干、恢复硬共享或组合模块。下一步只能依据完整结果重新评审，不承诺无论结果如何发明新网络。
