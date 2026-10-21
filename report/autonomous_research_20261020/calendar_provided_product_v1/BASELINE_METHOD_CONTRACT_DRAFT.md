# 日历提供产品：最小强基线方法合同草案

本文件是事前方法与接口草案，不是执行锁或模型结果；真实拟合、验证预测、模型重放均未开始。它不更改已完成的提供产品资格，不复活旧 C-v1、RAW 或 EIS 的 STOP，也不主张模型创新。

## 数据与预测对象

复用资格锁 `697e7d385e4174049e634786f62495e66ff535407c52807e1a43eaa9d8b90f85` 和资格结果 SHA256 `ef12b24c54d95da8b33b1f16b2855f6e5951a8479904cd246e3253b68b8c62bc`。120 train、41 val 的四记录合格前缀全部预测；119 train/5165 点及39 val/1809 点有未来监督，另3个合格前缀仍保存完整预测但不评分。25个不足四记录的原成员保留原资格状态；test46和pending27不解码。

共同可用信息为四个提供容量比 `q=Q/Q0`、四个真实历史日坐标和名义 type/SOC/T；绝对 Q0 不另作输入。首比值1和第四比值锚点各司其职。四记录横跨34–2212天，不称等早期时长、在线完成时刻或标准健康真值；本阶段是同名义条件跨电池的离线提供产品预测。

固定未来日格 `h=0..7305`，所有161前缀均保存7306点。时间一律 weeks，绝对年龄 `a=t4/7`，未来 `a+h/7`；无真实终点/寿命/未来有效长度归一化或按可评分区间截断。source监督可仅在已提供标签对应的固定日格计算逐query独立函数；这是等价计算优化，并非训练不知道未来标签位置。

## 模型与唯一固定预算

|臂|固定定义|参数估计/拟合预算|
|---|---|---|
|HOLD|始终输出本电池第四比值|161 context，0 fit|
|LINEAR|`q4+s*(t-t4)`；以前四点最终锚定 MAE 的闭式加权中位数斜率估计|161 local fit|
|SQRT|`q4+s*(sqrt(t)-sqrt(t4))`；同上|161 local fit|
|POWER|`q4-(a_pct/100)*(t^b-t4^b)`；`a_pct∈[0,1000], b∈[0,10]`|161 local fit|
|POOLED_TREND|全局+同名义条件偏差，固定线性及sqrt年龄差基；全局ridge `1e-8`、条件偏差ridge `1e-3`|1 shared fit|
|BLOCK_GP|复用上述均值；合法条件内 exact 残余 GP，跨条件残余核为0|1 shared fit；最终36 posterior块另计|
|ET42/3407|300树、minleaf3、maxfeatures1.0、squared_error、单线程|2 shared fit|
|MLP42/3407|两层128/64 GELU、标量无bias输出头零初始化、无dropout|2 shared fit|

合计 **483 local 参数估计 + 6 shared fits**，另1个 train-prefix scaler、36 GP posterior块；HOLD不假计为拟合。无候选搜索、重启、超预算救援、额外种子或预训练。

LINEAR/SQRT 不限制退化方向。POWER 保持原百分比 family/bounds，给定b时令 `x=t4^b-tk^b`、`y=100*(qk-q4)`，以x为权重对y/x取加权中位数，再clip到[0,1000]；b=0规范取a=0。仅对b作一次1D differential_evolution：seed2024、popsize15、maxiter200、tol1e-8、atol1e-12、polishFalse、workers1。该 profile 算法及最终锚定MAE目标不同于作者原始二维参数优化，不称严格复现。有限但到预算的结果明确记录；非有限或硬失败停止该单元，不变成HOLD。

## Shared 信息、目标与数值规则

scaler仅120 train前缀拟合：4ratio、4历史天数、SOC、T共10维均值/std；type train词表加UNK。static维D=11+K。ET/MLP在static后追加固定绝对年龄基 `[t/52,sqrt(t/52),log1p(t/52)]`；不使用query集合统计。所有预测为 `q4+g(age+h)-g(age)`，先作difference再加锚点，h0精确为q4，不单调化、不裁剪。

人口趋势仅用锚点、年龄和type/SOC/T派生的名义条件，全局曲线+条件偏差均使用 `[sqrt(t/52),t/52]` 的锚定差。未监督条件的偏差按固定ridge解自然为0，不移角色、删条件或使用val补训。它是群体信息控制，不宣称利用了全部个体前缀。

ET按普通future ratio拟合，最后做预测差；MLP直接对最终锚定预测作加权L1。这是标准强基线资格比较，**不是相同loss/输出算子或有效容量匹配消融**。权重先condition等权、再cell等权、再该cell未来记录等权，并缩放为训练行平均1；重复日期按原记录保留。MLP AdamW lr1e-3/wd1e-4、batch256、max100epoch、patience10、clip1、CPU FP32、线程1（由执行runner固定）；source-val condition-macro MAE逐epoch选checkpoint，严格改善，平局取早。最大每seed2100步、合计4200步；实际步数/epoch/选择结果逐单元登记。输出头无bias，参数数 `128D+8832`，不以死参数补容量。

GP时间坐标 `u=log1p(t/52)`，核为条件指示×prefix RBF×锚定差分 Matern3/2。prefix核只用source标准化四ratio+四历史时间。时间核采用 `kt(t,t')-kt(t4,t')-kt(t,t4')+kt(t4,t4')`，使h0残余严格为0。4个共享正参数为时间/前缀长度、信号/噪声幅度；初值(1,1,1,.1)，幅度相对source人口均值残差RMS s（下界1e-6）；长度bounds分别[.05,10]/[.1,10]，相对幅度bounds[.1,10]/[.001,2]。训练噪声对角为 `sigma_n²/row_weight`，固定jitter `1e-10*s²`。只一次source Gaussian marginal likelihood L-BFGS-B（解析梯度、maxiter25、最多60次实际NLL评估、无restart）；固定核/固定jitter，硬失败不换核/子集。source每条件exact，不把待预测query放进fit；nmax470、Σn³=339979217来自已公开支持数，只支持成本可行性，不猜速度。记录NLL attempts/evaluations、迭代、Cholesky次数、36最终块及是否收敛；仅输出预测均值，不宣称校准可信区间。

## 选择、冻结、报告与失败

source-val标签用于MLP每epoch选checkpoint；因此最终预测barrier前并非val标签盲。固定模型均完成后统一冻结所有val完整预测，再报告最终所有方法，barrier只防依据部分结果修改未完成训练。报告按原primary逐cell→同条件→条件等权MAE，及RMSE/MAPE、四固定未来窗、逐cell比例/水平残余分量；神经/ET两seed先平均cell风险，不把seed当额外电池。不把同条件val当未见条件外推，也不以最优域/窗口替代主指标。

每次fit的callback在尝试/更新前后/epoch及优化器评估时向runner交账；异常仍保存实际消耗和最后状态，禁止自动重试。私有保存完整selected/last/optimizer/RNG、历史、scaler身份、逐cell预测、mask/标签（按各角色合法调用），公开仅匿名聚合/hash/计数。预算耗尽但有限结果须标注；硬失败不能删样或宣称已完成。人工验收仅手算/形状/纯forward与backward，**0模型fit、0optimizer更新**。

优势：同时覆盖自有四点函数、群体信息、强共享直接模型及有合理均值的长程GP，能直接发现结构改动前的基线缺口。风险：四记录时长及名义条件差异、反复使用val的开发曝光、函数/树/NN目标差异、GP先验与条件块不能识别因果动力学；两seed不是独立泛化证明。证据定位置信度高；性能与新机制收益尚无证据。

## 代码接口（只内存计算，runner掌握文件/角色）

`fit_local(arm,prefix,progress_callback=None)->FittedModel`

`fit_shared(arm,seed,train_prefixes,train_targets,preprocessor,validation=None,mean_state=None,progress_callback=None)->FittedModel`

`validation=(val_prefixes,val_targets)`；targets为 `dict[uid, data.TargetRecord]`，仅其mask有效记录参与目标；`mean_state`为已经拟合的人口趋势FittedModel，不在GP内重复拟合。

`predict_grid(fitted,prefixes,preprocessor,grid=None)->float64[N,M]`，默认M7306。

`save_model(fitted,directory,scaler_sha256=None)->manifest`；`load_model(directory)->FittedModel`。模型函数不自行读取TARGETS、全局缓存或角色文件。callback payload包含event与截至当时consumption，checkpoint事件携selected/last参数、optimizer/RNG供runner私有持久化。实际执行须另经root协议/锁审查发布，本草案不等同授权启动。
