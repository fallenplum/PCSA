# SRSR表征、预测头与RLinear机制分解

## 固定研究范围

从6711b12625b9386e44c86069ebb4b6f0c8951ea7建立独立分支codex/srsr-representation-head-mechanism-v1。复用576块电池、十域LODO、31415／2024／1234、原source划分与合法支持。输入继续为前100条provided records的VIQ与point mask，物理循环编号仍未认证，继承静态容量phase mask的既有披露。

本轮登记360次新增神经训练，上限1,440,000次成功更新。B为270次轻量未来头训练，D为90次RLinear对照。A另有900个固定正则的解析线性拟合，C新增训练为0。原90个端到端SRSR模型及30个原RLinear复用，未来轨迹主评价480单元。

全部新source拟合、selected重放和900个A拟合封存后，统一执行新增target缓存与评价。历史target与三个种子已有研发曝光，当前结果属于条件性确认。

## A 统一anchor读出

分别恢复Flow、Direct、Query联合训练的90个SR111编码器，冻结全部参数并保持eval。给condition_pool注册临时forward-pre-hook，捕获masked mean64与last64组成的128维历史汇聚。原latent头的参数不进入线性probe。

固定使用一个含intercept的Ridge读出，目标为mean encoded anchor MSE加1e−3乘权重平方范数，intercept不惩罚。FP64求解，标准化仅使用当前probe训练集合中的合法anchor行。训练标准差不高于1e−8的特征列统一屏蔽，不根据验证或目标结果重选正则。评价使用原FP32 native转换。

每个编码器上下文拟合一个完整source读出，另外分别排除九个source来源拟合其余八域读出，共10个解析拟合。留来源读出只在相应来源的source-validation电池评分。无合法anchor支持记录缺失，队列保留。

源域检查命名为读出层留来源诊断。编码器此前已接触九个source来源的监督及验证选模，这些来源并非对编码器全新。主要target比较为Flow训练表征与Direct／Query训练表征的统一probe anchor MAE，另报RMSE、MAPE、有符号偏差及支持数。此项检验线性可读性，不能替代全部信息量或物理可识别性判断。

## B 冻结表征后的三类未来头

完整三编码器来源乘三未来头，每格十折三种子，共270次。每份编码器内部，三个新头读取同一128维summary和同一原模型冻结anchor。source-train缓存K40／60／80／100，source-validation及target只使用K100。未生成的缓存槽显式缺失，未来头先按登记cutoff选择合法槽，再执行数值运算。

Flow与Query内部的state_projection、condition_pool和generator从认证未训练初始化重新构建，避免复用旧selected latent坐标。Flow使用原16维解析推进及decoder，Query直接复用原SharedTimeQuery.readout，Direct复用原128→128预测头和初始化键。相同seed与head在三个编码器来源之间初值完全相同。

| 新头 | 可训练参数 | 部署冻结核心 | 部署合计 |
| --- | --- | --- | --- |
| Flow | 17,864 | 97,773 | 115,637 |
| Direct | 16,512 | 97,773 | 114,285 |
| Query | 17,856 | 97,773 | 115,629 |

冻结核心包括历史编码器以及仍服务原anchor的旧state与condition映射。训练期间只运行缓存上的新未来头，部署合计同时计入旧冻结核心。与原端到端比较时，冻结、重新初始化、未来与anchor映射分离、优化及选模轨迹同时改变，不能将差异全部归因于冻结。

Direct在固定128个未来坐标自由输出残差。Flow／Query保留原零时距残差约束。主要比较是每个固定编码器内部Flow对Direct与Query，共六项。报告各来源、种子、近远端及与旧端到端结果的差异，不预设差距不显著等于等效。

## C 潜在速率与长时距诊断

固定原SR111-Flow的30个selected，source与target各保存16维初态、rate、mean、D初态与D趋近状态。tau为记录偏移除以1000。固定偏移100／200／400／800／1200／2000／4000，不依未来寿命或有效支持选择探针。

报告lambda乘tau、exp负lambda tau、相对趋近距离、初始输出右导数、预测与实际累计下降差、原六窗口及同电池近远端支持。连续Flow探针与原128节点dense插值预测分别保存。只在合法anchor与未来观测同时支持时比较实际下降量，缺失支持显式记录。

lambda仅为潜在变化速率。各mode在不同种子间缺乏物理同一性。状态趋近并不直接保证非线性decoder输出或误差改善，趋近水平也不能把尚未观测完的轨迹当作已知真实终点。

## D RLinear的合法坐标链与时间函数

原FULL-LINEAR三十单元复用。三个新增配置分别为RAW-LINEAR、NORM-LINEAR与FULL-MLP，各三十单元。

三条坐标链共同保留可学习channel affine及其undo。RAW将instance mean设为0、std设为1，输入仍为原source标准化R。NORM使用原prefix统计进行标准化，在输出端撤销affine后省略mean／std恢复。FULL恢复原mean／std。该设置避免关闭标准化后再次重复加入原统计量。

前三种Linear身份均16,630参数。FULL-MLP只将共享100→129时间Linear替换为100→56→129 GELU，共16,610参数，少20参数。源监督、mask、SOH单位及共享1200→1读出相同。

RAW对NORM检验当前affine包裹下的标准化作用，NORM对FULL检验统计恢复的条件增量，FULL-MLP对FULL-LINEAR检验近等参数时间函数族差异。最后一项同时改变非线性和隐藏因子化，未单独检验所有时间混合的存在必要性。归一化及逆变换还处理300个mask通道，收益不能单独归于电池绝对幅值。

## 优化、选模与保存

新神经拟合延用AdamW、lr3e−4、wd0.01、FP32、有效batch32／micro8、clip1、每100次成功更新验证。上限4000，原1500步重置耐心及其后10次无改善规则，最早2500步早停。update0不参与选模。原BOTH多前缀MSE及完整有效batch合法分母保持一致。B的anchor项为固定日志项，其对新未来头梯度为零。

所有推理进程显式关闭TF32并启用相同确定性后端。旧selected来源核验原认证SHA，并按原登记restore tolerance与旧source归档比较，保存逐位是否一致及最大差异。本轮新缓存及新selected恢复要求逐位一致。

验证候选保存query与anchor，并用不可变监督NPZ的SHA引用关联原标签和mask。独立复算从query重建原dense插值。selected、source与target保留完整canonical数组。每次更新保留原优化器事务与恢复记录。

主统计先平均同电池三个已拟合种子风险，再做域内电池及十域等权。10,000次域内配对电池bootstrap，随机种子20261113。A两项、B六项、D三项分别报告普通95%及各自Bonferroni条件区间。源域读出留来源的重叠上下文采用描述性汇总，不伪装独立电池。

本轮优势是把线性可读性、固定表示上的预测函数和坐标运算分别检验。风险包括既有编码器及种子曝光、线性probe选择依赖、B的映射共享变化、D的参数化差异，以及不同时间窗的可观测支持变化。所有负向域和缺失单元保留。

公开代码、配置、脱敏聚合、认证与中文结论推送新分支。原始VIQ、逐电池标签、模型权重、表示缓存、probe系数和逐电池预测保存在私有E盘归档。
