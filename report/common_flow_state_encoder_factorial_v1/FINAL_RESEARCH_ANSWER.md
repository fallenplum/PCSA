# 固定未来Flow的状态推断与条件骨干对照

**24条新增训练、8个认证复用单元、32个核心评价单元完成。**

四臂共享r16未来状态、未来Flow函数、decoder、anchor接口与原BOTH多前缀监督。条件骨干比较发生在跨记录路径，局部循环内Mamba前端在四臂保留。

## 四臂绝对风险

|方法|队列|四域等权MAPE %|native MAE|native RMSE|电池等权MAPE %|电池等权MAE|
|---|---|---:|---:|---:|---:|---:|
|OM16|source|1.861869|0.016573|0.021484|1.880183|0.016829|
|OM16|target|9.467861|0.088281|0.092522|10.610473|0.097243|
|PM16|source|1.834522|0.016318|0.021423|1.866927|0.016712|
|PM16|target|9.712382|0.090280|0.095120|10.706682|0.098038|
|OA16|source|1.985370|0.017710|0.022834|2.035515|0.018280|
|OA16|target|10.169013|0.093994|0.098633|10.779901|0.098512|
|PA16|source|1.881885|0.016777|0.021880|1.926494|0.017300|
|PA16|target|9.720020|0.090179|0.094689|10.479444|0.095923|

所有主比较使用seeds3407/2024。同电池风险先按seed平均，再按域内电池与四个目标域等权。source在各context内先按来源等权，再平均四context。电池等权列保留source的重复context出现。

## 共同未来端下的观察器增量

### D_M

比较为R(PM16)−R(OM16)。MAPE增益+0.244521个百分点，97.5%区间[+0.032746, +0.449144]，方向分类为POSITIVE_CONDITIONAL_INTERVAL。
native MAE增益+0.001999，探索性95%区间[+0.000264, +0.003697]。
target两seed的MAPE/MAE增益分别为3407 +0.675392/+0.005764，2024 -0.186351/-0.001767。
source两seed的MAPE/MAE增益分别为3407 -0.045418/-0.000420，2024 -0.009276/-0.000090。
逐域MAPE/MAE增益和MAPE改善电池数为HUST -0.832237/-0.007873，16/44，RWTH +1.886944/+0.016379，48/48，ISU_ILCC -0.349745/-0.003057，14/142，MATR +0.273122/+0.002545，71/103。
四项实用性参考全部满足的结果为False。逐项结果为{'relative_MAPE_gain_at_least2pct': True, 'native_MAE_gain_at_least0005': True, 'two_seed_macro_MAPE_MAE_gains_positive': False, 'at_least_three_of_four_domains_MAPE_gain_positive': False}。
各域同电池近远端native MAE超过5%的警示存在性为True。

### D_A

比较为R(PA16)−R(OA16)。MAPE增益-0.448993个百分点，97.5%区间[-0.554860, -0.330097]，方向分类为NEGATIVE_CONDITIONAL_INTERVAL。
native MAE增益-0.003815，探索性95%区间[-0.004736, -0.002812]。
target两seed的MAPE/MAE增益分别为3407 -0.310614/-0.002646，2024 -0.587372/-0.004984。
source两seed的MAPE/MAE增益分别为3407 -0.029048/-0.000277，2024 -0.177923/-0.001589。
逐域MAPE/MAE增益和MAPE改善电池数为HUST +0.251148/+0.002520，15/44，RWTH -1.793630/-0.015411，0/48，ISU_ILCC -0.002593/+0.000014，69/142，MATR -0.250896/-0.002383，45/103。
四项实用性参考全部满足的结果为False。逐项结果为{'relative_MAPE_gain_at_least2pct': False, 'native_MAE_gain_at_least0005': False, 'two_seed_macro_MAPE_MAE_gains_positive': False, 'at_least_three_of_four_domains_MAPE_gain_positive': False}。
各域同电池近远端native MAE超过5%的警示存在性为True。

D_M在共同未来接口下比较Mamba条件路径的整套状态推断模块，D_A比较Attention条件路径的同一差异。观察器的历史生成器、measurement及gain共5824个专用参数，pooled状态映射为5816个活跃参数。函数类、非线性和优化路径的差别与这套模块替换一同存在。D_M还伴随旧OM16与新PM16训练平台的差异，平台范围在下文单列。

两项主MAPE各97.5%配对区间用于名义95%的两比较家族控制。MAE、RMSE及次比较均使用探索性95%区间。实用性参考分别为相对MAPE至少2%、native MAE增益至少0.0005、两个seed宏MAPE/MAE均正、至少3/4域主MAPE改善。窗口代价单独限制稳健性表述，各项正向子结果完整保留。

## 条件骨干差异与结构交互

|对比|候选/对照|MAPE增益 pp|探索性95%区间|native MAE增益|
|---|---|---:|---|---:|
|BACKBONE_O|OM16/OA16|+0.701152|[+0.473559, +0.932251]|+0.005713|
|BACKBONE_P|PM16/PA16|+0.007638|[-0.227526, +0.226157]|-0.000101|

BACKBONE_O使用R(OA16)−R(OM16)，BACKBONE_P使用R(PA16)−R(PM16)，正值表示相应状态推断下的Mamba条件路径风险较低。每域、每seed、胜率和窗口代价与两项主比较一并保存在配套表。

I=D_M−D_A，其探索性区间为
- MAPE点估计+0.693514，95%区间[+0.546022, +0.834471]。
- MAE点估计+0.005814，95%区间[+0.004419, +0.007157]。
- RMSE点估计+0.006542，95%区间[+0.005191, +0.007845]。

I描述状态推断增量随条件骨干变化的差值，其解释结合四臂绝对风险、两个D和source方向。某个控制较弱也可能放大I。OM16的8条历史训练来自Linux/A6000，PM16的8条来自本轮Windows/4060。OA16的HUST两条在本机完成，其余三域迁移至服务器，其中RWTH3407含本机前100更新及跨平台INTENT恢复。PA16的8条在服务器训练。D_M、BACKBONE_P和I包含平台路径混杂，D_A与BACKBONE_O在HUST也含该差异，RWTH3407另保留混合轨迹。跨记录M/A比较的范围限于固定局部Mamba前端和共同未来Flow的本矩阵。

## 四个研究问题的直接答复

1. 相同未来Flow和监督下，观察器的target宏MAPE增量在M条件为+0.244521个百分点，在A条件为-0.448993个百分点。该增量比较整套预测—校正状态推断与同容量量级池化初态映射，D_M同时保留历史训练平台的混杂范围。
2. 骨干依赖由I=+0.693514及其95%区间[+0.546022, +0.834471]描述，同时核对两种状态推断下的BACKBONE_O/BACKBONE_P。source方向与target方向均在上文分列。
3. D_M在2/4域主MAPE有利，D_A在1/4域有利。逐域时距代价、基数及同电池支持见下表。
4. D_M满足全部实用性参考的结果为False，D_A为False。本矩阵提供固定接口下的结构贡献证据，方法原创性与物理状态解释需结合已有研究及独立机制证据。

## 各seed的完整结果

|方法|seed|队列|MAPE %|native MAE|native RMSE|
|---|---|---|---:|---:|---:|
|OM16|3407|source|1.879669|0.016718|0.021770|
|OM16|3407|target|9.121883|0.084936|0.088903|
|PM16|3407|source|1.834251|0.016299|0.021505|
|PM16|3407|target|9.797275|0.090700|0.095483|
|OA16|3407|source|1.921325|0.017146|0.022256|
|OA16|3407|target|10.042050|0.093106|0.097833|
|PA16|3407|source|1.892278|0.016870|0.021974|
|PA16|3407|target|9.731436|0.090461|0.094782|
|OM16|2024|source|1.844068|0.016428|0.021198|
|OM16|2024|target|9.813838|0.091627|0.096142|
|PM16|2024|source|1.834793|0.016338|0.021341|
|PM16|2024|target|9.627488|0.089859|0.094757|
|OA16|2024|source|2.049415|0.018273|0.023412|
|OA16|2024|target|10.295975|0.094882|0.099432|
|PA16|2024|source|1.871491|0.016684|0.021786|
|PA16|2024|target|9.708603|0.089897|0.094596|

## 时距与来源代价

near101–200、mid201–500、far501–1000、tail1001–5000沿provided record坐标评分。主队列保留原337块电池，近远比较使用两端均有合法支持的同电池交集。各域支持、点数、改善/恶化组合及tie见NEAR_FAR_SAME_CELL。

|对比|组别|域|窗口|交集电池数|对照native MAE|候选native MAE|绝对增加|相对恶化|
|---|---|---|---|---:|---:|---:|---:|---:|
|D_M|MATCHED_TWO|HUST|far1000|44|0.122957|0.131750|+0.008792|7.15%|
|D_M|MATCHED_TWO|ISU_ILCC|near|115|0.052376|0.055122|+0.002745|5.24%|
|D_M|SEED2024|HUST|far1000|44|0.133878|0.152791|+0.018913|14.13%|
|D_M|SEED2024|RWTH|far1000|48|0.011869|0.018327|+0.006458|54.41%|
|D_M|SEED2024|ISU_ILCC|near|115|0.050696|0.056524|+0.005828|11.50%|
|D_A|MATCHED_TWO|RWTH|near|48|0.063360|0.086852|+0.023492|37.08%|
|D_A|MATCHED_TWO|RWTH|far1000|48|0.027034|0.036755|+0.009721|35.96%|
|D_A|MATCHED_TWO|MATR|near|81|0.118579|0.124673|+0.006095|5.14%|
|D_A|SEED3407|RWTH|near|48|0.065418|0.079610|+0.014192|21.69%|
|D_A|SEED3407|ISU_ILCC|near|115|0.050081|0.052865|+0.002785|5.56%|
|D_A|SEED3407|MATR|near|81|0.117565|0.126195|+0.008630|7.34%|
|D_A|SEED2024|HUST|far1000|44|0.110294|0.115969|+0.005675|5.15%|
|D_A|SEED2024|RWTH|near|48|0.061302|0.094094|+0.032792|53.49%|
|D_A|SEED2024|RWTH|far1000|48|0.027650|0.049153|+0.021503|77.77%|
|BACKBONE_O|MATCHED_TWO|HUST|far1000|44|0.120441|0.131750|+0.011309|9.39%|
|BACKBONE_O|MATCHED_TWO|ISU_ILCC|near|115|0.052140|0.055122|+0.002981|5.72%|
|BACKBONE_O|MATCHED_TWO|ISU_ILCC|far1000|115|0.074112|0.078651|+0.004539|6.13%|
|BACKBONE_O|SEED3407|HUST|near|44|0.088416|0.095768|+0.007352|8.32%|
|BACKBONE_O|SEED3407|MATR|far1000|81|0.156518|0.165099|+0.008581|5.48%|
|BACKBONE_O|SEED2024|HUST|far1000|44|0.115969|0.152791|+0.036822|31.75%|
|BACKBONE_O|SEED2024|ISU_ILCC|near|115|0.051415|0.056524|+0.005109|9.94%|
|BACKBONE_O|SEED2024|ISU_ILCC|far1000|115|0.073647|0.079571|+0.005924|8.04%|
|BACKBONE_P|MATCHED_TWO|HUST|near|44|0.102230|0.108321|+0.006092|5.96%|
|BACKBONE_P|MATCHED_TWO|MATR|near|81|0.118579|0.125053|+0.006475|5.46%|
|BACKBONE_P|SEED3407|HUST|near|44|0.098149|0.103993|+0.005844|5.95%|
|BACKBONE_P|SEED3407|ISU_ILCC|near|115|0.050081|0.054057|+0.003976|7.94%|
|BACKBONE_P|SEED3407|ISU_ILCC|far1000|115|0.073898|0.079155|+0.005257|7.11%|
|BACKBONE_P|SEED3407|MATR|near|81|0.117565|0.127474|+0.009909|8.43%|
|BACKBONE_P|SEED3407|MATR|far1000|81|0.152570|0.160293|+0.007724|5.06%|
|BACKBONE_P|SEED2024|HUST|near|44|0.106311|0.112650|+0.006339|5.96%|
|BACKBONE_P|SEED2024|HUST|far1000|44|0.110294|0.133878|+0.023585|21.38%|

DOMAIN_WINDOW_RISKS同时保留未触发警示的行、MAPE/RMSE变化及绝对基数。DOMAIN_REMOVAL_SENSITIVITY完整报告四次描述性删域。逐电池改善比例与域均值同时给出，空窗口使用N/A。水平与centered MSE沿原评分定义，完整数据保存在PER_DOMAIN和WINDOW_RESULTS。

## 历史工件与参数身份

|方法|seed|活跃参数|总参数|动作|
|---|---|---:|---:|---|
|OM16|3407|100533|100533|认证复用|
|OM16|2024|100533|100533|认证复用|
|PM16|3407|100525|100525|本轮从原初值训练|
|PM16|2024|100525|100525|本轮从原初值训练|
|OA16|3407|100725|100725|本轮从原初值训练|
|OA16|2024|100725|100725|本轮从原初值训练|
|PA16|3407|100717|100717|本轮从原初值训练|
|PA16|2024|100717|100717|本轮从原初值训练|

公共模块初值匹配由初始化认证与合成验收记录提供。同骨干的P比O少8个活跃参数，OA比OM多192个参数，对应原Attention的FF88配置。OM16复用原O-BOTH/O-MULTI的8个单元。旧P-MULTI使用r64及旧未来读出，单列为历史参考。PM16使用本轮共同r16未来端及5816参数的初态映射。

预检中，Windows Torch2.9.1+cu126的原始constructor与Linux Torch2.9.1+cu128存在21–24个state item差异，最大绝对差约3.81e-6。LOCAL_CONSTRUCTOR_INITIALIZATION_DIFFERENCE保留原FAIL，INITIALIZER_PLATFORM_DIFFERENCES保留逐项平台记录。
canonical初值来自服务器CPU导出的四份原始M/A未训练构造，覆盖两个seed。导出记录为0次模型forward、0次optimizer更新、0次服务器GPU训练，且未使用selected参数。M两seed的完整初始化hash与历史工件匹配。各新增训练环境恢复同一observer canonical state。P分支另通过认证的未训练Windows CPU四张量projection归档恢复跨CPU初值，并核对原8项完整初值hash。CANONICAL_INITIALIZER_PROVENANCE和CANONICAL_INITIALIZER_AUTHENTICATION提供来源与认证记录。
canonical恢复支持公共初值逐位匹配。24条新增轨迹的实际构成为Windows完整轨迹10条、Linux完整轨迹13条、跨平台续训1条，8条OM16沿历史认证归档复用。训练轨迹和selected验证来源见执行平台补充。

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

HISTORICAL_COORDINATE_*保留上一轮坐标对照，HISTORICAL_MULTIPREFIX_PRIMARY_RESULTS保留原多前缀历史与seed42发现结果。COORD未晋级的记录、原BOTH正结果及硬共享NO-GO均作为历史证据保存。

## 研究解释边界与成本

新增成功更新共86000，上限96000。24条source训练均按K100全程点加权native MAPE选模，全部source选择封存后统一评价target。32单元保存64份私有source/target预测、标签及mask档案。
新selected的同环境预测独立复算容差沿用1e-10，复用归档以原SHA认证并直接复算已保存风险。初始化平台差异和跨平台source选做复算的差异分别保留，沿用各自原容差。实际环境与复算状态见执行锁、平台报告和验收收据。
TRAINING_LEDGER和SUPERVISION_AND_CUTOFF_COST提供更新、尝试、主辅样本呈现、标签访问、前向微批、所选update、显存及时间。相同更新上限对应的实际计算随状态推断路径变化。CUDA event跨度包含主机队列和GPU争用，按原记录解释。
本轮沿原F100+A100+0.25(FK+AK)监督。先前COORD改变了风险度量，独立零均值起点与未来标签噪声还可使变化标签噪声和起点噪声产生−Var(epsilon_K)协方差。该代数反例限定负交叉项的解释，本数据的实际噪声结构仍待证据。
source191次context出现只有56个提供ID，source区间没有独立电池抽样。target区间先平均两个已拟合seed的风险，再固定域内配对重采样10000次，保留历史开发曝光及训练随机性边界。
输入合同为最早100条VIQ与point_mask，继承静态容量阈值影响相位mask的上游限制。provided record坐标及合法标签支持沿原定义。
本轮可形成的贡献证据由两个观察器增量、两个骨干次比较、I及来源/时距反例共同决定。已有潜在状态预测—校正和结构化SSM方法提供文献背景，方法原创性及物理可识别性仍需独立论证。
该有界实验的交付到本报告为止。后续立项依据本轮完整source证据、绝对风险和反例重新评审。

<!-- EXECUTION_RUNTIME_SUPPLEMENT -->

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
