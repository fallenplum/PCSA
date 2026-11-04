# 多前缀起点—变化坐标：双架构匹配对照

**执行状态：16条新增训练、16个复用单元、32个核心评价单元完成。**

本轮只改变K40/60/80辅助监督坐标，K100主目标、0.25权重、标签、scaler、输入和同架构初始化保持原合同。分别呈现两项主结果、资源标准和窗口限制，不用总STOP掩盖局部正结果；不根据target自动替换模型或重新调权重。

## 本轮双种子主结果

|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|电池等权MAE|
|---|---|---:|---:|---:|---:|---:|
|O-BOTH|source|1.861869|0.016573|0.021484|1.880183|0.016829|
|O-BOTH|target|9.467861|0.088281|0.092522|10.610473|0.097243|
|O-COORD|source|1.823644|0.016219|0.021274|1.873027|0.016745|
|O-COORD|target|9.644065|0.089716|0.094360|10.827455|0.099117|
|P-BOTH|source|1.902848|0.016867|0.021715|1.887578|0.016817|
|P-BOTH|target|9.749989|0.090725|0.096201|10.949576|0.100339|
|P-COORD|source|1.944428|0.017202|0.022401|1.918688|0.017071|
|P-COORD|target|9.774807|0.090744|0.096185|10.838719|0.099174|

仅seeds3407/2024。先平均同电池种子风险，再固定四域等权；不是预测集成。source先在每个context按来源等权，再平均四context；其电池等权敏感性保留重复context出现，不能当独立样本量。

## 两项主要坐标对照

### G_O_COORD：O-BOTH→O-COORD

MAPE增益-0.176204个百分点，97.5%区间[-0.306918, -0.047721]；判断：NEGATIVE_CONDITIONAL_INTERVAL。
native MAE增益-0.001435，探索性95%区间[-0.002547, -0.000357]。
target各seed：3407：MAPE +0.100705，MAE +0.000742；2024：MAPE -0.453113，MAE -0.003611。
source各seed：3407：MAPE -0.004304，MAE -0.000003；2024：MAPE +0.080753，MAE +0.000711。
逐域：HUST：MAPE +1.027535，MAE +0.009439，MAPE改善30/44；RWTH：MAPE -1.134817，MAE -0.009709，MAPE改善0/48；ISU_ILCC：MAPE -0.059420，MAE -0.000456，MAPE改善45/142；MATR：MAPE -0.538114，MAE -0.005011，MAPE改善8/103。
资源标准是否全部满足：False；分别为{'relative_MAPE_gain_at_least2pct': False, 'native_MAE_gain_at_least0005': False, 'two_seed_macro_MAPE_MAE_gains_positive': False, 'at_least_three_of_four_domains_MAPE_gain_positive': False}。
逐域同电池窗口>5%警示是否存在：True。窗口限制与资源标准分开，不抹去已观察到的子结果。

### G_P_COORD：P-BOTH→P-COORD

MAPE增益-0.024818个百分点，97.5%区间[-0.148941, +0.095438]；判断：INTERVAL_INCLUDES_ZERO_NOT_EQUIVALENCE。
native MAE增益-0.000019，探索性95%区间[-0.001069, +0.001003]。
target各seed：3407：MAPE +0.073312，MAE +0.000842；2024：MAPE -0.122948，MAE -0.000881。
source各seed：3407：MAPE -0.076052，MAE -0.000618；2024：MAPE -0.007109，MAE -0.000052。
逐域：HUST：MAPE +0.147385，MAE +0.001486，MAPE改善28/44；RWTH：MAPE -0.914458，MAE -0.007854，MAPE改善0/48；ISU_ILCC：MAPE +0.153443，MAE +0.001435，MAPE改善50/142；MATR：MAPE +0.514358，MAE +0.004857，MAPE改善78/103。
资源标准是否全部满足：False；分别为{'relative_MAPE_gain_at_least2pct': False, 'native_MAE_gain_at_least0005': False, 'two_seed_macro_MAPE_MAE_gains_positive': False, 'at_least_three_of_four_domains_MAPE_gain_positive': True}。
逐域同电池窗口>5%警示是否存在：True。窗口限制与资源标准分开，不抹去已观察到的子结果。

两项主要MAPE比较各97.5%域内配对bootstrap区间，构成两项MAPE家族的名义95% Bonferroni控制；native MAE及结构交互95%为探索性。区间包含零不等于无效或等价，未预登记等价检验。

资源标准预登记为相对MAPE≥2%、native MAE增益≥0.0005、两seed宏MAPE/MAE增益均正、至少3/4域主MAPE改善。它们是继续投入的标准，不是自然定律、录用标准或未见域安全证明。逐域时距反例始终单列。

## 结构与坐标目标的探索性交互

I_COORD = [R(O-BOTH)−R(O-COORD)]−[R(P-BOTH)−R(P-COORD)]。
I_COORD(MAPE)=-0.151386，探索性95%区间[-0.311646, +0.007455]。
I_COORD(MAE)=-0.001415，探索性95%区间[-0.002972, +0.000125]。

正值只说明坐标改动在观察器上的平均增量大于pooled；不能证明观察器不可替代或Mamba专属物理机制。两架构都改善且相近时，应保留通用监督优化解释；只pooled改善时不能强称观察器必要。

## 逐域近远端与水平/形状代价

近101–200、远501–1000均为provided record坐标；仅在两端均有合法支持的同一块电池上配对。交集数、点数、四种改善/恶化组合及tie均保留。

|比较|组别|域|窗口|同电池数|MAE相对恶化|native MAE绝对增加|
|---|---|---|---|---:|---:|---:|
|G_O_COORD|MATCHED_TWO|HUST|near|44|7.49%|+0.006944|
|G_O_COORD|MATCHED_TWO|RWTH|near|48|84.95%|+0.013743|
|G_O_COORD|MATCHED_TWO|RWTH|far1000|48|51.27%|+0.007556|
|G_O_COORD|SEED3407|HUST|near|44|7.86%|+0.007523|
|G_O_COORD|SEED3407|HUST|far1000|44|8.31%|+0.009204|
|G_O_COORD|SEED3407|RWTH|near|48|16.81%|+0.003883|
|G_O_COORD|SEED2024|HUST|near|44|7.10%|+0.006365|
|G_O_COORD|SEED2024|RWTH|near|48|255.14%|+0.023603|
|G_O_COORD|SEED2024|RWTH|far1000|48|91.31%|+0.016734|
|G_O_COORD|SEED2024|MATR|near|81|9.13%|+0.010609|
|G_O_COORD|SEED2024|MATR|far1000|81|5.27%|+0.008596|
|G_P_COORD|MATCHED_TWO|RWTH|near|48|12.89%|+0.006935|
|G_P_COORD|MATCHED_TWO|RWTH|far1000|48|12.33%|+0.001462|
|G_P_COORD|SEED3407|HUST|far1000|44|7.78%|+0.007317|
|G_P_COORD|SEED3407|RWTH|far1000|48|137.42%|+0.009935|
|G_P_COORD|SEED2024|RWTH|near|48|23.87%|+0.011751|
|G_P_COORD|SEED2024|MATR|far1000|81|9.23%|+0.014283|

DOMAIN_WINDOW_RISKS同时给MAPE/RMSE、绝对变化及未触发警示的行。全部四次删域敏感性只作描述，不授权删域、换权或路由。水平MSE是整条合法轨迹平均有符号误差的平方，centered MSE为去均值残余；两者不是anchor监督的因果归因，也不能从宏RMSE平方倒推。

## source误差坐标机制诊断

注册诊断状态：COMPLETE。完整逐unit/cutoff/role/aggregation行见COORDINATE_DIAGNOSTICS；缺权重或不支持的诊断保留NA，不填0或自动重训。
以下仅对相同架构/fold/seed/cutoff/聚合层级的selected配对结果求等权描述均值；query_weighted行本身按unit完整Nq归一，再在unit之间平均，不冒称全源点合并统计。负交叉项幅度为max(−cross_term,0)，其减小不自动证明性能改善。诊断误差平方沿原encoded定义；正式MAE/RMSE为native单位。

|架构|source cutoff|可配对unit数/8|旧负交叉幅度|新负交叉幅度|旧future MSE|新future MSE|
|---|---:|---:|---:|---:|---:|---:|
|O|40|8|0.00229277|0.00230173|0.0184081|0.0184643|
|O|60|8|0.00367224|0.00385541|0.0174925|0.017379|
|O|80|8|0.00330785|0.00362618|0.0167843|0.0165853|
|O|100|8|0.00523023|0.00606161|0.0164709|0.0163881|
|P|40|8|0.00262831|0.00236002|0.0172241|0.0180837|
|P|60|8|0.00356373|0.00443197|0.0167246|0.0172177|
|P|80|8|0.00342501|0.00402301|0.0161713|0.0169607|
|P|100|8|0.00518655|0.00692761|0.0161218|0.0169706|

恒等式只在约定支持与分母成立：old−coord=2Σpaired(e_a e_d)/Nq；没有合法起点但未来合法的点继续原future回退，Nq不改成paired计数。只有source结果支持时才讨论source误差抵消减少；target诊断只能作为封存后的反例或范围，不能回写动机。
负交叉项表示当前误差抵消，不能称故意作弊。selected处的统计不是完整训练史。本轮未进行可选参数块梯度测量；合成梯度路径验收不等于已观察训练中的梯度冲突消失。输出(a,d)坐标混合Hessian为零，不等于网络参数梯度正交或整体Hessian改善。

## 旧结果完整分离

|旧三seed方法|队列|MAPE %|native MAE|电池等权MAPE %|
|---|---|---:|---:|---:|
|P-SINGLE|source|1.998435|0.017690|1.982455|
|P-SINGLE|target|9.744225|0.090672|10.951842|
|O-SINGLE|source|1.942997|0.017306|1.943078|
|O-SINGLE|target|9.773476|0.091022|10.843714|
|O-MULTI|source|1.863716|0.016580|1.897744|
|O-MULTI|target|9.324600|0.086857|10.549128|
|P-MULTI|source|1.855759|0.016462|1.871130|
|P-MULTI|target|9.626285|0.089642|10.753833|

HISTORICAL_LOSS_*保存前一轮双种子损失归因，HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS保存原三种子结果及发现/补种子分组，均不混进本轮32单元主比较。旧BOTH正结果及硬共享NO-GO不会被本轮新目标反向改写。

## 成本、优势与解释限制

实际新增成功更新56600，上限64000；全部16条均按K100 source全程点加权native MAPE选模后封存，才统一评价target。32单元保存source/target共64份私有预测/标签/mask档案。新档案附scaler/query身份；复用旧NPZ保持字节、以认证身份绑定scaler。旧selected缺失只限制诊断，不自动增加训练。
TRAINING_LEDGER、SUPERVISION_AND_CUTOFF_COST与诊断meta/diagnostic_costs分别记录训练和诊断计算。标签访问不是独立新标签，坐标形式改变的运算不冒称等FLOPs；CUDA event跨度含主机队列空隙与共享GPU争用，不是独占SM运行时间。
优势：模型和标签固定、辅助权重固定、误差交叉项可精确核验、包含普通pooled同改动控制。风险：起点标签噪声会传播进未来残差，去掉有益抵消可能让绝对预测变差；共享参数仍有耦合；局部输出曲率不能保证神经网络全局收敛或跨域泛化。
两个种子不是新测试电池；四target域已研发曝光。所有区间条件于固定四域与已训练权重，不覆盖未知域及全部训练随机性。source191次出现仅56个提供ID，不独立bootstrap。输入仍VIQ/point_mask；上游静态容量阈值mask限制保留，不宣称整个加工链无元数据。
固定队列的数值结论以独立复算为依据；物理可识别性、论文原创性和新来源推广仍需额外证据。原old损失在自由输出空间已能确定正确anchor/change，不存在本轮已证明修复的必然不可辨识性。
本轮报告后停止，不按target调辅助权重、不加seed或r64/fixedgain、共享生成器、EPO/Carry/QSR/PCGrad。候选未受益时保留旧BOTH；候选只有范围内受益时保留反例，重新立项仍须source机制与匹配比较支持。
