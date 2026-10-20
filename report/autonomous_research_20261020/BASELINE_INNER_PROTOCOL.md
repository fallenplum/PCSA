# C-v1 已暴露inner风险描述：独立阶段预登记

日期：2026-10-21。**当前仅实现独立入口并进行人工数据验收，尚未启动真实inner、未打开真实inner数值数组、未生成新执行锁、未执行真实模型推理或新增训练。** 当前source资格试验继续受原锁约束；不修改其中`inner_evaluations_allowed=0`。完成代码与人工验收不表示已批准真实inner执行。

## 目的与证据身份

在同一C-v1提供记录容量代理、相同信息和已经完成的source选模下，描述七个基线在既有已暴露inner域上的风险。它既不是新模型筛选，也不是独立测试或CCF B/A达标证明；新阶段或新锁不能消除既往开发暴露。

四个既有任务仍为outer_HUST/inner_ISU_ILCC、outer_ISU_ILCC/inner_MATR、outer_RWTH/inner_Stanford_2、outer_MATR/inner_Tongji。outer字段只标识任务，本阶段仍不打开outer数组或评分。C-v1与旧L不合并排名、归因或重新解释。

## 启动门槛

以下门槛必须同时满足，并由root在source审计完成后记录决定；本文件不自动授权脚本绕过门槛：

1. 原source资格试验32神经、20闭式Ridge、8函数单元全部完成；失败/未完成、额外尝试和消耗如实保存。
2. 原`SOURCE_COMPLETION.json`、全部receipt及选中工件哈希一致，独立`RECOMPUTATION.json`为PASS；共同输入/支持、初始化、MAE选模、Ridge alpha、更新/空batch和共享epoch顺序审计通过。
3. 无未解决的实质性数据/执行合同冲突。不能为让某模型晋级而删域、删电池、改scaler、标签、支持或重选epoch。这里不设置事后“某模型必须胜出”的性能门槛。
4. 在正式预测前单独提交本阶段代码、验收和独立执行锁；锁绑定旧source锁及复算身份、32选中神经权重、4个已选Ridge参数/alpha、两函数定义、原source scaler及既有C-inner前缀/标签文件身份。文件名和成员白名单以核实后的既有manifest为准，不凭猜测重建数据。

若审计不通过，记录停止原因；不修改原source锁使其表面合规，不通过重训或新标签制造另一个“同基线”实验。

## 固定预测预算：44包，新增训练0

|类别|复用对象|预测包数|
|---|---|---:|
|神经|BS_MLP、SOH_TCN、SOH_TRANSFORMER、FITS_CORE，各4任务×种子42/3407的原source-MAE选中checkpoint|32|
|Ridge|每任务只复用source五alpha搜索已选的一个参数文件|4|
|无全局训练函数|ANCHOR_HOLD、ANCHORED_OLS，各4任务|8|
|合计|七基线全部保留|44|

不评估未选Ridge alpha，不在inner重选神经epoch、种子或架构；不训练A/B新网络、校准头、路由、teacher或联合微调。OLS按既定算法计算每电池前缀局部斜率，属于预测计算，需报告局部估计数，不说没有计算。确定性预测各保存一份，不伪造两个训练种子。

## 信息与推理合同

保持source阶段的C-v1标签、原有效mask、前100完整观测、source拟合scaler、固定128 query与相同encoded坐标。模型forward仅接收合法100维S及本电池z100；不传RAW、域/电池身份、未来标签、有效长度、未来mask或future control。

只读既有C-inner前缀及原source scaler构造输入，不从inner拟合均值/方差。还原真实容量比例仍为`0.8+0.2*encoded`；它是本合同的容量代理，不升级为实验室RPT SOH。原记录99是anchor，预测查询为固定`100..4999`原float32 grid，不按电池真实寿命/未来长度重标坐标。

全部模型CPU FP32、FITS complex64，eval模式关闭dropout，采用与source evaluator一致的`torch.no_grad`，不建立optimizer或AMP GradScaler。restore后检查state与旧source receipt绑定身份；只抽取原模型状态用于推理，不恢复优化循环。Ridge零source支持query继续零残差回退anchor；OLS不挑窗口、不裁剪负预测；FITS不新增起点约束。

原source代码、模型与参数文件保持只读。新脚本不能通过旧runner的source-only接口打开inner；需独立白名单加载器，对prefix与future标签分别验身份。新增的阶段锁仅授权本登记的inner预测，不回写原资格阶段的权限或证据。

**解码边界。** NPZ存储格式允许前缀与future成员共存；实际既有HCLD C缓存使用`inner_prefix.npz`及`inner_future_after_barrier.npz`，但不以物理分存作为安全假设。预测前只允许白名单解码`S`、`soh_encoded`、`z100`、`ids`、`domains`五项，生成私有prefix-only投影；不遍历所有成员解码。对源文件和future文件计算完整字节哈希只验证身份，不等于实例化未来标签。`target`与未来`mask`在44包预测冻结且其屏障提交已核验推送到对应远端分支之前不得实例化。输入ID/域只用于私有对齐，不能进入模型forward。只复用已存在的标签文件和原receipt，不调用旧materialize或重建标签。

额外进行来源ID一致性核验：source gate通过后，仅白名单解码原已绑定train/val NPZ的`ids`，检查本task的inner与train/val均不重叠，并保留来源哈希。不解码这两个source文件的标签、mask或RAW，不重新拟合统计量，也不扩大为全面数据审计。

## 执行顺序与可审实现设计

独立脚本为`scripts/run_autonomous_capacity_baseline_inner.py`，提供`prepare`、`freeze`、`predict-one`、`score-all`四个入口。代码只在人工工件上验收；真实执行由root在source完成复算后单独决定。

1. **prepare / freeze。** prepare硬检查60个source完成单元及独立复算PASS，然后核实既有C-inner文件/manifest/scaler及模型身份，登记过去暴露。仅五项白名单解码并生成私有prefix-only投影；future只读取原receipt元数据和文件哈希。freeze要求人工验收通过、协议/代码/验收已在指定reviewed commit中，生成独立新锁，绑定旧锁、复算、44项清单、32权重/4Ridge参数、scaler、prefix/future/manifest哈希、初值身份与全部支持规则。不重清洗或插值标签。
2. **predict-one。** 每个单元只读取prefix-only投影、source参数和scaler，生成全部128-query与5000位置预测；先保存不含future标签的私有预测包及匿名公开receipt。逐包发布代码/配置/状态/哈希，不上传ID、权重、原始数组或私人绝对路径。RUNNING或FAILED不自动重试forward；已有COMPLETE只能核验哈希后跳过，不能重新推理。模型restore核实原source checkpoint、初始化和数据身份，不恢复optimizer或训练循环。
3. **44包预测屏障。** 所有预测冻结、哈希清单保存并推送后，才统一打开inner未来标签进行评分。不能边读部分inner指标边修改其余预测；支持来自既有评分合同，不能按预测表现挑队列。
4. **score-all。** 要求显式提供完整40位`--barrier-published-sha`。只读Git核验该提交中的屏障字节和当前屏障相同、显式远端`https://github.com/fallenplum/PCSA.git`的专用分支已发布该提交或后继提交后，才能打开future。不能依赖本worktree指向其他仓库的origin，也不修改remote或全局配置。统一形成44份私有prediction/target/mask包；复用source阶段独立NumPy评分实现，不声称第三套独立实现，不新增训练或forward。公开域/种子/总体聚合、支持、配对改善与中文局限报告；所有ID、逐电池数值、权重及私人绝对路径保留本地。最终核验远端提交身份后本阶段停止。

实现必须验：共存NPZ只白名单解码五项、source门槛先于任何prefix解码、checkpoint恢复身份、FAILED/RUNNING无自动forward、44包及远端发布屏障先于标签解码、共同评分支持和零支持处理。人工数据验收不建立optimizer、不消耗优化更新；不打开真实inner数组。私有输出为`.cache/autonomous_research_20261020/baseline_inner/`，公开输出为`results/autonomous_research_20261020/baseline_inner/`。冻结的source生产代码和旧锁始终不改。

## 预先固定指标与比较

主指标沿用source资格阶段真实容量比例MAE；同时保留逐电池RMSE、MAPE、有符号偏差、负预测比例。评分支持仍为原mask且还原target>.01、排除前100；不按inner更改阈值、裁剪预测或剔除模型失败域。全未来、近端[100,150)、原100–200/300/500及500–5000窗口、τ50/100/200/400全部报告；τ是记录偏移。

逐电池每种子先计算全未来`b=mean(error)`和`r=error−b`，报告`b²`与残余MSE；窗口另保留交叉项。b依赖未来标签，仅离线误差分解，不作为部署校准或路由依据，不转写为MAPE可加归因。

神经结果先同task跨两个种子平均，再四task等权；任务内先逐电池、再现有域等权。确定性模型每task一份；缺支持位置/域标NA并保留支持数。两种子不是独立电池，任务/开发队列重复不构成独立复制。

固定六个模型对BS_MLP的配对比较：TCN、Transformer、FITS_CORE、选中Ridge、ANCHOR_HOLD、ANCHORED_OLS。保留各域/种子/时距的改善和反例。逐电池改善先同电池内平均两个神经种子，再计比例；确定性预测只计一次。不基于inner挑“最佳模型”作为新的训练路径，不以某一有利指标替代主MAE。默认只报告描述性风险，不用两种子制造显著性。

## 可写、不可写与停止

**可写：**选中source模型在这些已暴露C-inner队列中的跨域风险、退化或改进覆盖、水平/残余误差和支持边界。**不可写：**新颖架构已成立、强基线已证明RAW无信息、旧L参考机制已被解释、严格独立泛化成立、潜态电化学因果已识别或达到CCF录用标准。

优势是复用固定source选择、全部七基线一次性评分、保存可复算误差形状。风险是开发域已经暴露、source任务训练重叠、容量代理与标准健康不等价及长尾支持有限。结果不授权自动追加训练、RPT修复、outer、Na/Zn或其他新阶段；下一立项需明确的新证据和独立合同。
