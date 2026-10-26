# C-v1 BS_MLP：128 Query 目标函数与读出表示的零训练审计

登记日期：2026-10-27。实施分支：`codex/query-objective-head-audit-20261027`。建分支基点：`efbde2017fa827fd63446a8b3bc8582f257277f6`。

本文是后续零训练诊断的执行协议，不是已完成实验或新 head 的训练授权。既有 MSE/L1 结果已暴露；本轮不得称事前预测、独立验证或消除历史开发暴露。用户已确认本轮对象为 **C-v1 的 BS_MLP**，不切换旧 L、HCR、RAW 模型或其它标签。

## 1. 问题与不变量

本轮分开回答：

1. 在既有完全匹配的 BS_MLP 中，仅改变 Query MSE/L1 后，误差的水平项、残余项及不同记录距离如何变化？
2. 固定原 128 节点及线性插值读出，真实未来标签在这一表示空间中的重建误差是多少？现有预测与该离线表示参照的差距发生在哪里？
3. 哪些现象可以约束后续匹配 head 假设，哪些解释仍不能区分？

固定模型为 `AnchoredBSMLP`：标准化的容量历史 `S[0:100] → Linear(100,128) → GELU → Dropout(.1) → Linear(128,128)`，加本电池已观察记录 99 的 encoded anchor `z100` 一次，共 29,440 个可训练参数。保持原普通初始化，不加入零初始化 head、额外绝对输入、条件变量或归一化。此处仅描述已完成模型，不构造或调用该模型。

原 MSE 与 L1 已完成四任务×两种子各 8 次训练。原 CPU FP32、AdamW lr=3e-4、weight_decay=1e-4、batch=32、max_epochs=40、patience=10、clip=1、source-validation 等电池/等域 dense MAE 严格改善选模规则保持原样；已有 selected 权重不重新选择。本轮没有新的 checkpoint 选择。

C-v1 的目标仍是原提供记录的容量比例代理 `max discharge-Ah / (prefix-static nominal-Ah × DoD)`，encoded 坐标为 `(ratio-.8)/.2`。不将它改称已认证 RPT SOH、连续物理循环或已核实 EOL。记录索引区间不改称物理阶段。

## 2. 任务、种子与唯一数值输入白名单

保留全部四任务：

|任务标识|种子|
|---|---|
|`outer_HUST__inner_ISU_ILCC`|42、3407|
|`outer_ISU_ILCC__inner_MATR`|42、3407|
|`outer_RWTH__inner_Stanford_2`|42、3407|
|`outer_MATR__inner_Tongji`|42、3407|

`outer/inner` 在这里仅为旧任务标识。本轮只允许以下 **20 个**既有 NPZ，其中 16 个 source-validation 包用于误差诊断，4 个 source-train 包仅用于监督支持计数：

- 8 个 MSE：旧研究树私有根 `.cache/autonomous_research_20261020/baselines/<task>__BS_MLP__seed<seed>/selected_source_val_predictions_labels_masks.npz`。
- 8 个 L1：旧研究树私有根 `.cache/autonomous_research_20261020/c_v1_l1_baseline_v1/<task>__BS_MLP__seed<seed>/selected_source_val_predictions_labels_masks.npz`。
- 4 个 MSE seed42：旧研究树私有根 `.cache/autonomous_research_20261020/baselines/<task>__BS_MLP__seed42/selected_source_train_predictions_labels_masks.npz`。每任务固定一份，不额外打开 seed3407 或 L1 train 包。

源研究树只读访问，由私有执行锁保存实际路径；公开制品仅记录相对角色、任务、种子和哈希，不保存私人绝对路径。禁止扫描目录后自动纳入其它包，禁止用缺文件时重新推理或重新训练来补齐。

16 个 val 包只读使用原保存键：`queries`、`prediction`、`target`、`mask`、`original_target_mask`、`ids`、`domains`、`anchor_encoded`、`query_positions`。这些键的存在、维度、dtype、有限性和身份对应须验收；不把其它数组自动引入分析。4 个 train 包**仅显式解码** `original_target_mask`、`ids`、`domains`、`query_positions` 四键，不解码 `target`、`prediction`、`queries`、`mask`、`anchor_encoded`，不遍历解码其余字段。`ids/domains` 仅用于配对、分组和私有输出，不作为预测输入或后续路由。

允许读取并散列既有锁、source 完成凭据、source receipt、协议和源码等身份元数据。除上述四个 train mask/grid 与身份字段外，不打开 train 的其它数值数组；不打开任何 inner/outer 数值数组或权重文件，不读取原 RAW、source 原数据、其它模型的保存数值，不执行 `torch.load`、模型 forward 或旧训练/评分 CLI。既有 inner 聚合即使存在，也不参与本轮结果或决策。

## 3. 执行锁与消费账

数值解码之前，冻结本协议、分析实现、独立核验实现和合成测试。执行锁必须逐项登记：

1. 分支、基点、审核后的代码 commit、协议 SHA256，以及本轮全部实际执行代码/测试/依赖源码的 SHA256；不把随后生成的锁自身放进其依赖清单。
2. 20 个精确输入角色及其当前字节 SHA256，并与相应旧 source receipt 的私有工件哈希核对；每个输入角色绑定允许解码的字段白名单。没有身份匹配就停止，不替换输入。
3. 原 MSE source 锁 `488bb6e304fe26d88ffda3ada9aa828f3848f80f78e279c9084f064d9bcb2a54`、L1 source 锁 `b3f1f81103ebb52953cd5c1ba741e700818f26e98cad5bc875789853c9f27dc7`、两套 source 完成凭据及 16 个 source receipt 哈希。
4. 所有任务、种子、指标、固定窗口、两种 Oracle 的定义、数值算法及其 dtype/版本、误差核验规则、禁止访问的角色、预期交付清单。
5. 新增神经训练 fit=0、可部署预测器训练 fit=0、optimizer.step=0、backward=0、model forward=0、checkpoint decode=0、inner/outer 数值读取=0、train 标签/预测解码=0。另独立登记 16 个 val 包九键解码数、4 个 train 包四键解码数和 train-mask 支持计数，不能把 train mask 访问写成“完全未打开 train NPZ”。

LS Oracle 使用未来真值为每块电池求解离线系数，是有标签的解析投影，不能用“0 fit”隐瞒该计算。另记 `oracle_linear_solves`、重复标签复用数、失败数、秩与支持数。它不学习可部署的共享预测器，也不消耗新的神经训练预算。合成验收不调用任何 optimizer。

freeze 后任何输入、源码或规则哈希不一致均停止并保留异常；不得看结果后改窗口、支持、精度、样本、方法或增加候选来获得预期结论。数值核验阈值只用于浮点一致性，必须在读数值前登记，不作为机制晋级阈值。

数值核验固定为：既有 summary 复算沿原 `atol=1e-11, rtol=2e-10`；新增 `math.fsum` 与 NumPy moment、误差恒等式及同 FP64 插值空间的 LS 下界验收使用 `1e-12 + 1e-10*max(1,abs(actual),abs(expected))`。原 FP32 插值重放沿原每点 `8*eps32*max(1,abs(expected))`。均在真实数值读取前锁定，不作科学显著性或晋级阈值。

## 4. 输入身份、支持与坐标验收

每个 task/seed 内，MSE 与 L1 按原 ID 一一配对，要求相同 ID 顺序、domain、目标、original mask、anchor、saved grid 及有效评分支持；跨种子相同任务也核对这些共同数据。只改变 loss 的历史凭据和初值哈希沿原锁验证，不重新构造参数。

原评分支持严格为：

`full_score_mask = original_target_mask & (target_encoded.astype(float64)*.2+.8 > .01) & (record_index >= 100)`。

要求该重建 mask 与包内保存的 `mask` 完全一致。有效位置的 target、queries、prediction 必须有限，形状与原合同一致；缺失值不能被当成零标签。不为本轮增加 target 筛选、寿命阈值、修补 mask 或删掉任何任务/电池。异常停止而非静默取交集。无某窗口支持的电池照实登记，不算成零误差。

原训练取标签的索引为 `numpy.rint(numpy.linspace(100,4999,128,dtype=float64))`，保留 nearest-even 规则。原推理位置是包内 `query_positions` 保存的 float32 `torch.linspace(100,4999,128)`。须核对为原已冻结网格，**不将整数取标签索引偷偷替换成插值位置，也不将网格改成整数**。两个坐标约定的差异另行报告；训练 query loss 与 dense 评分的差异不能只归因于 MSE/L1。

按原 `dense_from_queries` 的 float32 算法复算已保存 query 到 dense prediction 的映射：对每个整数未来记录 `t=100..4999`，以 `searchsorted(saved_grid,t).clip(1,127)` 取得左右节点，以原线性权重插值。仅验证未来坐标，不借本轮重建 prefix 输入。报告最大差异与异常，不能事后切换新的插值器来改善结果。

### 4.1 原训练监督支持的固定描述

仅用四个已登记 train 包的 `original_target_mask`，按原 `rint_query_indices` 计每个 query 节点的训练电池支持、各 domain 支持；同时报告 `index>=100` 的逐记录 dense mask 支持、总有效点数，以及每对相邻节点的两个端点同时有效的电池数、两节点之间整个整数区间连续有效的电池数。节点/区间坐标和 mask 与旧训练使用约定一致，不移动节点或补标签；逐点 dense 支持与“整个区间有效”的支持分列，不相互替代。

这里的 train 支持是原监督 mask 支持，不是带 native target>.01 筛选的评分支持；由于禁止解码 train target，本轮不推测或重建其正值阈值支持。已保存 val 的原评分支持与训练 query/dense mask 支持分角色展示，不用验证标签修改训练支持。不读取 RAW/source 原数组复核数据，不重新生成 scaler。

train mask 只描述哪些节点被原合同监督、哪些区间缺乏节点覆盖，不能由支持数量直接断言误差成因；无支持或稀疏支持照实保留，不据此修正监督、合并节点、调整 query 网格、添加新损失或删除评价窗口。跨任务重复电池不当额外独立支持证据。

## 5. 既有预测的固定复核与误差分解

MSE 和 L1 原预测的主要评价使用各自完全相同的原 `full_score_mask`。真实容量比例误差为 `e=.2*(prediction_encoded-target_encoded)`。保留 MAE、逐电池 RMSE、MAPE、signed bias、MSE、负容量比例预测比例及全部支持数；不得以 RMSE/MAPE 替代原 MAE 主比较，也不能把 L1 在 query 上训练称为直接优化 dense 等域 MAE。

先按每块电池 full 支持计算 `b_full=mean(e)`。对任一固定窗口 W，保留原分解：

`MSE_W = b_full^2 + mean_W((e-b_full)^2) + 2*b_full*mean_W(e-b_full)`。

分别报告 `bias_W`、`level_mse_full=b_full^2`、`residual_mse_using_full_bias`、`cross_term` 和总 MSE，并独立核对恒等式。full 的交叉项在数值误差内为零；near/far 不能删掉交叉项或把窗口 residual 当成去掉本窗口均值后的纯形状误差。

为明确“窗口自身的水平与形状”，同时固定报告窗口自身中心化的描述性分解：`b_W=mean_W(e)`、`local_level_mse=b_W^2`、`local_centered_mse=mean_W((e-b_W)^2)`，且 `MSE_W=local_level_mse+local_centered_mse`。字段名称与原 full-bias 分解区分。两种分解均为离线标签分析，不是部署校准、可观测修正量或电化学机制。

窗口全部预先固定，不根据结果另开窗口：

|名称|数组索引范围，左闭右开|
|---|---|
|`full`|[100,5000)|
|`near_100_150`|[100,150)|
|`100_200`|[100,200)|
|`100_300`|[100,300)|
|`100_500`|[100,500)|
|`500_5000`|[500,5000)|
|`tau50/100/200/400`|分别为单记录 [99+τ,100+τ)|

τ 继续称记录偏移，不改称已核验物理循环距离。部分区间互相重叠，不把窗口统计相加当作全轨迹分解。

## 6. Oracle A：真实 query 标签节点的严格支持重建

这一参照只问：若原查询槽取得其原监督索引上的真实标签，按原网格插值会出现什么误差？它直接使用未来真值，不是模型推理，也不是表示空间的最优解。

1. 节点 j 的值固定为该电池 `target_encoded[rint_query_indices[j]]`；在 saved_grid[j] 上解释该值，保留原训练索引/推理网格约定。
2. 仅在节点原评分支持有效且标签有限时使用该节点。禁止用零填充、最近有效标签、跨缺失段补值或延长末端标签。
3. 整数 t 的重建只在原 full_score_mask[t] 有效、左右原节点有效、且左右节点对应的两个整数标签索引之间（含端点）的原评分支持连续全部有效时计分；必须位于原网格的覆盖范围内。这里使用与原插值相同的左右节点选择规则，不因权重恰为零而放宽另一端或区间支持。
4. 未满足上述条件的原有效记录记为“节点/区间不支持”，不强行重建、不以零误差计入。

每个电池/任务/domain/window 报告原有效点数、成功重建点数、覆盖率、零覆盖电池数、有效节点数及不能重建的原因。另公开聚合的每节点/每区间支持，避免短寿电池或缺失位置退出造成假象。

对 Oracle A、MSE、L1 的直接误差比较只在同一电池、同一窗口的共同诊断支持上进行；共同支持预测的 `b_full` 从其共同 full 支持重新计算并单独命名，不借用原 full 支持分解。原 MSE/L1 主结果始终保留完整原支持，不能用这一子集替换主队列。Oracle A 在该子集的误差不是全原支持的误差下界，也不保证优于原预测。

## 7. Oracle B：固定 128 维线性插值空间的 masked LS

对每块电池构建 `B ∈ R^(4900×128)`，每行仅含原 saved_grid 上线性插值的左右两个权重。网格使用保存的 float32 数值再转 float64，求解及统计使用 float64。除原固定插值外，不加入样条、额外节点、平滑项、单调约束、锚点等式、正则化、趋势项、寿命归一化或其它自由度。原 query 输出已经包含 anchor，自由的 128 个输出值与“固定 anchor 加自由残差”拥有同一线性输出空间，不再额外加一次 anchor。

只在该电池原 full_score_mask 有效未来位置，使用 native target `y=.2*encoded+.8`，固定求解 `q_star=argmin_q ||B_valid q-y_valid||_2^2`。采用 NumPy float64 `lstsq` 的 SVD 最小二乘；截断参数冻结为 `rcond=machine_epsilon_float64*max(B_valid.shape)`，不搜索 rcond。报告有效点数、数值秩、128 列中有支持的列、奇异值摘要、残差及求解异常。秩不足如实保留，最小范数系数本身不作物理解释；求解失败停止该次执行，不改算法或容差救援。

该解只对 **full 原支持、未加权逐点 MSE/RMSE** 是所定义线性空间的离线表示下界。原逐电池 RMSE 再等电池/等域/种子/任务聚合，保留同一支持及原聚合顺序。它不是 MAE/MAPE 最优解，不是可预测性上限、泛化能力或可部署模型。输出它的 MAE/MAPE 只作同一 LS 解的描述，必须标注“不是该指标下界”。

仅求 full 的一个解，再报告该解在原 near/far/其余固定窗口上的误差和分解；不为各窗口重新解一个最优系数。因此子窗口 RMSE 也不能称独立下界。禁止用其未来标签系数训练 head、拟合校准、做域路由、挑样本或从验证标签生成新的训练目标。

浮点边界必须说明：LS 定义的是该固定插值空间的 float64 数学投影，原部署插值含 float32 舍入。独立报告把既有 query 代入同一 B 与原保存 float32 dense 的差异，并在同一 B 表示内核验 LS full SSE 不高于既有 query 的 full SSE；不把舍入差异冒称机制收益。既有预测的主指标仍用保存的 prediction，不改写旧结果。独立核验实现不得调用主实现的求解/指标函数来冒称独立复算。

同一任务的目标与支持在两个种子和两种损失间应完全相同；Oracle 可在核验后复用解，并记录实际求解次数。复用仅减少相同标签投影的计算，不产生额外独立电池证据。

## 8. 聚合、配对与不确定性

保持旧规则：先逐电池计算风险，域内电池等权、任务内 domain 等权，再 seed 等权、四任务等权。RMSE 是逐电池 RMSE 的相应平均，不是总体 MSE 开根。主对比保留每任务、每 domain、每 seed、窗口及其支持数；不只展示最好的域、种子或窗口。

逐电池改善比例先在同 task 同 seed 的同支持电池配对上计算；跨 seed 的汇总按同 task 同 ID 先平均风险再判方向，不平均预测。任务内报告比例，最后四任务比例等权；另列电池出现数和可核实的去重 ID 数，不把跨任务、跨 seed 的出现数当独立样本。本轮不新增置信区间、显著性检验或根据结果调节阈值。

Oracle A 的共同支持覆盖与 Oracle B 的原完整支持分栏报告，不能在不同队列之间直接相减解释收益。source-validation 已用于选择现有 checkpoint，所有本轮现象属于开发集上的回顾性诊断。

## 9. 交付、结论范围与停止

必须交付执行锁、只读输入身份清单、消费账、验收和独立复算记录、支持/覆盖表、原 MSE/L1 全指标、逐电池/域/种子结果、两种 Oracle 的结果及限定、负结果和异常清单。逐电池标签、ID、预测、Oracle 系数和绝对路径仅留私有；远端仅保存代码、测试、哈希与聚合报告，不推原数据、标签或权重。

固定公开表为 UNITS、DOMAINS、TASKS、SEEDS、OVERALL、COMPARISONS、ORACLE_COVERAGE、SAMPLE_WINDOW_COVERAGE、TRAIN_NODE_SUPPORT、TRAIN_DOMAIN_NODE_SUPPORT、TRAIN_DENSE_SUPPORT 共 11 份 CSV。dense train 支持只表示原标签 mask 的可用性，实际训练损失仍仅用原 128 个索引，不能称已接受 dense 监督。

**优势**：不增加训练或信息预算，直接检查原节点密度、线性读出表示与实际残差形态，能够区分“表示本身容不下曲线”与“实际预测尚未接近该表示的标签投影”等有限陈述。

**风险**：Oracle 读取未来标签；低 Oracle 误差不保证仅凭前100条历史可以预测这些系数。原训练目标、输入信息、有限样本、梯度尺度、优化路径、early stopping、head 与隐层共同作用仍可能产生差距；Oracle 不能单独定位是 head 失效。节点真值参照的共同支持可能偏向较长、较完整轨迹，128 空间 LS 可能秩亏，旧容量代理及重复开发曝光仍限制外推。

若存在跨两种子、多个任务/域并具有明确支持的相同误差模式，下一步仅提出与该具体模式对应的匹配 head 假设，并说明还需怎样控制输入、参数、初始化、损失、预算和选模；本轮不预设或生成训练矩阵，不自动执行该假设。若模式混合或解释不可辨识，结论就是保留不确定性，不反复追加 Oracle 或诊断寻找预期故事。

不能写“Oracle 很小，所以原 head 已被证明稳定失败”“换高级 head 必然改善”“L1 解决表示问题”“真实退化状态已经反解”或“达到 CCF B/A 标准”。只能按实际证据区分已核验的工程事实、有限队列的描述性模式和仍待训练验证的结构假设。工程完整性、当前诊断现象、域外/物理机制分别给出置信度，不捏造成功概率。

**本轮以零训练诊断和报告结束。** 不重训 MSE/L1，不训练任何 head，不扩大任务/种子，不读取白名单之外的 train 数值或任何 inner/outer 数值，不运行 outer、RAW、HCR、Na/Zn 或其它后续研究。未通过的身份/支持/数值验收按实际失败或未完成登记，不能称实验已经完成。
