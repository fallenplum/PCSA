# PCSA：固定 PM16 的来源—电池风险权重对照 V1

日期：2026-11-05  
状态：待执行设计；本文件没有声称已运行新模型。  
仓库：`fallenplum/PCSA`  
基点：`6e08b59ff1d58267c68c5c781343dd33de604a53`  
建议分支：`codex/pm16-risk-weighting-v1`

## 0. 决定与范围

Linux确认已经完成。固定r16未来Flow下，PM16的两种子四域MAPE为9.160728%，OM16为9.467861%；对应Attention的池化/观测器为9.720020%/10.049105%。原结构交互在环境补齐后未复现。关闭当前观测器必要性、硬共享、COORD、EPO、Carry与QSR的扩展；保留所有历史正负结果。当前PM16是这组受控比较的简化强基线，不声称已经超过所有方法或形成原创算法。

本轮不再做环境确认，不引入新网络，不搜索新损失超参数。只研究一个已在源码确认的差别：原训练未来MSE在有效query点上平均，主结果则先按电池、再按目标数据来源等权。不同风险定义可以合法共存，并不是代码错误；但目前尚未验证它们的权重差异是否影响泛化。

新增8次训练：同一个PM16在各折按source来源等权、来源内电池等权、每块电池合法query等权的固定MSE替代目标。对照复用当前Linux PM16的8个selected。当前source选模规则不变，以隔离训练风险权重这一因素。该方案是普通加权经验风险基线，不是新Mamba，不是GroupDRO，也不提供未知域保证。

不得把训练权重对照写成目标MAPE的精确优化：训练仍用encoded平方误差与128个固定query，正式评分仍是dense重建上的native MAPE/MAE。对齐的是来源与电池层级的权重，不是误差函数、连续评分网格或未知目标分布。

## 1. 先读取并复用

- `report/common_flow_linux_confirmation_v1/FINAL_RESEARCH_ANSWER.md`
- `report/common_flow_linux_confirmation_v1/FINAL_EVIDENCE_REVIEW.md`
- 当前Linux确认的执行锁、初始化认证、训练台账、source重放和私有工件索引。
- `results/common_flow_linux_confirmation_v1/PRIMARY_RESULTS.csv`
- `results/common_flow_linux_confirmation_v1/PER_DOMAIN.csv`
- `scripts/common_flow_state_encoder_factorial/model.py`
- `scripts/common_flow_state_encoder_factorial/train.py`
- `scripts/state_dynamics_shared_flow/model.py`
- `scripts/mamba_flow_fair_confirmation/train.py` 中configuration、batch_losses、update_selection。
- 原PM16完整未训练state_dict与pooled投影归档的恢复入口。不能只调用同整数seed而重新生成初值。

不重审旧88/20/24/16/24/11次实验，不重新下载数据。旧研究支线保持封存。

## 2. 固定信息合同与模型

部署输入仅前100条provided records的VIQ和point_mask。source监督标签不作为输入；不读取目标域标签/真实寿命来生成权重；不输入SOH100、温度、材料、规定倍率、协议或dataset ID。继承原上游静态容量阈值影响mask的限制，不宣称整条加工链已经完全无元数据。

四个outer目标不变，每折source仍为其余九来源；身份、划分、scaler、V1.1、原合法标签支持、101–5000的128个固定query及dense插值不变。

模型完全复用PM16：局部前端、跨记录Mamba2、mean+last池化、128→40→16初态投影、r16未来Flow、state-only decoder和学习anchor全部不动。完整初值、共同模块、参数量、forward图与原PM16一致；不得从selected微调。

训练来源名只在训练loss端用于统计分组，类似现有LODO划分/评分使用来源名；不能送入forward、condition encoder、归一化分支或路由器。该项使用训练来源身份需要单独披露，不能说训练过程完全未用来源信息。

## 3. 先量化原权重，不预设它是根因

只读取各折source-train的身份和合法支持：

- 每来源电池数、具有合法future query的电池数；
- 每电池合法query数n_i，按来源报告范围和分位数；
- K=40/60/80/100各来源合法anchor数；
- 完整source训练集上的旧point-MSE系数质量，以及新风险的系数质量；
- 通过原确定性batch顺序，计算每个epoch旧batch随机归一化带来的实际标量系数分配，至多计算首个完整epoch，无需网络前向。

不能把标量系数质量叫作实际梯度范数，后者还取决于误差与参数Jacobian。旧batch中电池权重严格为n_i/Σ_batch n_j；全source点权重只是描述，不冒充有限batch比值梯度的无偏全数据表示。

该步骤与新训练连续执行，不单独停在权重报告；不依据target风险决定是否跑剩余单元。即使权重差别比预期小，也如实报告。

## 4. 新风险的精确定义

在一折固定source训练集合中共有N条电池样本，仍沿原全体样本的均匀随机排列构造batch。

对future项，令n_i为样本i在固定128query上的合法目标数，S_d^F为来源d中n_i>0的样本集合，N_d^F=|S_d^F|，D_F为N_d^F>0的来源数。

\[
L_F^{bal}=\frac1{D_F}\sum_{d:N_d^F>0}\frac1{N_d^F}\sum_{i\in S_d^F}\frac1{n_i}\sum_q M_{iq}(\hat y_{iq}-y_{iq})^2.
\]

对cutoff K的anchor项，令A_i^K为合法anchor指示，N_d^{A,K}为来源d中合法anchor的样本数，D_{A,K}为相应非空来源数。

\[
L_{A,K}^{bal}=\frac1{D_{A,K}}\sum_{d:N_d^{A,K}>0}\frac1{N_d^{A,K}}\sum_{i:d_i=d,A_i^K=1}(\hat a_i^K-y_i(K))^2.
\]

总目标仍为原任务组合：

\[
L^{bal}=L_{F,100}^{bal}+L_{A,100}^{bal}+0.25\bigl(L_{F,K}^{bal}+L_{A,K}^{bal}\bigr),\quad K\in\{40,60,80\}.
\]

短前缀的future仍使用同一组101–5000 query，不把41–100新增为future标签。每步K按原成功update轮换。所有主/辅助分支都保留，COORD不恢复。

空支持来源只对相应项排除并完整记录；若整个source某一项无合法标签，则该项为可微零并记NA。不能填造标签，不能为使每组等大删掉电池。

### 4.1 固定总体权重与batch估计

对均匀抽取的实际batch B（大小b，包括最后不足32的batch）：

\[
\hat L_F^{bal}=\frac1b\sum_{i\in B:n_i>0}\frac{N}{D_FN_{d_i}^F}\frac1{n_i}\sum_qM_{iq}(\hat y_{iq}-y_{iq})^2.
\]

\[
\hat L_{A,K}^{bal}=\frac1b\sum_{i\in B:A_i^K=1}\frac{N}{D_{A,K}N_{d_i}^{A,K}}(\hat a_i^K-y_i(K))^2.
\]

在参数固定、batch是该总体的均匀子集时，上式对定义的总体风险无偏；训练中参数逐batch变化时不能把整个epoch轨迹称为一条无偏全批轨迹。

**禁止在batch中再除以出现来源数、batch有效query总数或batch权重之和。**这些操作会定义另一种随机比值目标。对microbatch只累加损失分子，分母使用原有效batch的实际b。源总体N、D及N_d在训练前冻结，不根据误差动态更新。

所有公式在encoded SOH尺度下计算；仅评分时使用native=.8+.2*encoded。先mask再做差和平方，缺失NaN不能渗入梯度。n_i=0或anchor非法时相应项系数为0，不能给该条本不存在的监督。

## 5. 验收：有限合成测试，不做新真实数据调参

至少验证：

1. 两来源样本数和每电池query数不同的toy集合，公式与手算相同。
2. 枚举小总体的所有同大小batch，其平均损失/梯度等于新总体风险。
3. 相同有效batch拆成不同microbatch时损失、梯度一致。
4. N_d、D、cutoff anchor支持独立计算；某来源缺失anchor不污染future。
5. n_i=0、全部缺失、缺失NaN、末batch不足32均按定义处理。
6. 新模型forward与原PM16逐位一致，初值哈希一致，新增参数0。
7. 来源身份/权重不进入模型forward；cutoff以后的raw值变化不影响对应前缀输出。
8. K100主与短前缀辅助均用固定加权方式，辅助系数只乘一次0.25。

不训练toy模型，不用合成优化器更新堆验收。验收后直接进入8条正式训练。

## 6. 固定实验矩阵

|目标域|种子|新训练|复用控制|
|---|---:|---|---|
|HUST|3407|PM16-BAL|Linux PM16|
|HUST|2024|PM16-BAL|Linux PM16|
|RWTH|3407|PM16-BAL|Linux PM16|
|RWTH|2024|PM16-BAL|Linux PM16|
|ISU_ILCC|3407|PM16-BAL|Linux PM16|
|ISU_ILCC|2024|PM16-BAL|Linux PM16|
|MATR|3407|PM16-BAL|Linux PM16|
|MATR|2024|PM16-BAL|Linux PM16|

新增硬上限8条，成功更新上限32000。原8条按当前Linux确认的selected身份固定复用，不重选、不重新训练；缺失可从已认证持久位置恢复，不能为凑表增加第9条训练。

## 7. 优化与source选模

保持原Linux/A6000环境类及已认证初始化归档；明确记录库和device设置。不得回到Windows训练某一整臂，不进行跨平台迁移。只使用已有授权资源，无新付费资源。

FP32、AdamW lr3e-4、wd.01、betas .9/.999、eps1e-8、effective batch32、microbatch8、clip1、4000成功更新上限；每100更新验证，沿原1500后patience10规则。数据顺序和主辅随机调用顺序保持一致。

**source选模与早停仍用原K100全程point-weighted native MAPE。**不同时改成domain macro选择，也不事后择优选择器。本轮只测试固定选择规则下训练权重的总效应，承认选择准则与报告权重仍不完全一致。

source domain/cell宏指标只记录，不控制提前结束或配置调整。8条全部完成并封存source选择后，统一计算新target。历史目标曝光事实保留，不能称新盲测。

## 8. 评分与解释

唯一主要对照：R(原PM16)−R(PM16-BAL)。主指标仍为相同合法dense支持上的逐电池后四域等权MAPE。MAE/RMSE、每域每seed、电池等权、逐电池方向、全部删一域敏感性均报告。

主MAPE配对域内bootstrap10000次、seed20261105、95%区间；先平均同电池两seed风险，不将seed变成新电池。MAE等为探索性95%；没有跨所有比较的家族覆盖保证。source的191次出现仅56个提供ID，不做独立191电池推断。

近101–200/远501–1000沿原同电池交集；逐域>5%恶化必须和native绝对变化、基数并列。主337条队列不被交集替换。末段与空窗口照原规则报告。不要用某个均值解释全部电池、全部时距。

投入参考：相对MAPE改善至少2%、native MAE下降至少.0005、两seed平均方向均正、至少3/4域主MAPE改善。它们不是理论定律。逐域窗口代价和source方向另列，不用一个总GO/NO-GO抹去实际子结果。

若有效，只支持该固定再加权方案在当前协议下有收益；不能支持神经结构创新、物理状态辨识或未知域保证。若无效，不自动搜索group-DRO、权重温度、梯度投影或换骨干。保留当前PM16与全部原多前缀正结果，不继续平台复验。

## 9. 文献边界

已核对的相关原始文献：

- Gulrajani & Lopez-Paz, In Search of Lost Domain Generalization, ICLR 2021；arXiv:2007.01434。特别是模型选择是学习问题的一部分；源验证不自动等价于未知域表现。本文不据此改变我们的source划分或选模规则。
- Sagawa et al., Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization, ICLR 2020；arXiv:1911.08731。其第2节和第4节区分group DRO、普通ERM、重要性加权；已知训练group可以只用于目标而不作为测试输入。其鲁棒性范围依赖分布集合和泛化误差，不能移植成任意新实验室保证。

本轮只是固定来源等权基线，不实现min-max或自适应group weights。不得将普通风险再加权命名为新的Battery-Mamba机制。来源等权也不保证是未知目标最佳权重；小来源噪声可能被放大，权重方差可能改变优化路径。

## 10. 交付与结束

公开：简洁source权重质量表、固定8个新/8个复用清单、初值/环境/数据身份、训练配置与source封存、主要/逐域/逐seed/窗口结果、配对差与明确研究结论。

私有：selected、必要resume/optimizer/RNG、scaler、预测标签mask。不要上传RAW、单电池身份明细、凭证或私人绝对路径。复用原恢复框架；不重复生产数百份只改措辞的审计文档。

从基点建立独立分支，连续完成有限验收、8个固定训练、封存、评分与报告。不停在权重统计完成，不追加模型家族或超参数。该任务完成即结束风险权重对照；不承诺失败后自动创建下一轮。
