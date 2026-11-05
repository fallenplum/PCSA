# PM16：源域内跨来源预测迁移的有界验证 V1

**日期：2026-11-06。状态：新任务，未在PCSA真实数据上训练。**

本文件授权 **16次新增正式训练**，不是零训练评审。完成有限验收后连续执行16次训练、封存source选择、统一评价和报告。不要在文献整理、实现完成、第一种子完成或未达到某项资源参考时提前结束。只有数据泄漏、不可恢复的数值错误、缺失必需工件等真正执行阻断才暂停受影响单元，并明确记录。

## 0. 基点、任务目的与结论边界

- 仓库：`fallenplum/PCSA`。
- 基点：`88304768420ee0291d14e430c07b13415d549d86`。
- 新分支建议：`codex/pm16-source-transfer-meta-v1`。
- 关闭PG-Flow V1，保留其所有正负结果，不调beta/radius/probe或重新解释它为成功。
- 当前主基座：原Linux PM16，100,525个活跃参数，原BOTH多前缀监督。
- 新问题：在源训练批次内部，用某些来源改进预测头后，是否同时改善另一个来源？显式训练这种跨来源迁移，是否比同样计算但不按来源划分的控制更有效？
- 这是MLDG思想在现有预测头中的受控迁移验证，**不是已经形成原创的电池Mamba结构**，也不宣称复现了MAGNet完整模型。
- 新增：PM16-META-DOM、PM16-META-MIX，各4折×2种子，共16次。复用PM16与A-Q各8个单元，总计32个评价单元。

本任务不降低旧PG标准，不追溯改变旧NO-GO。不把当前目标四域重新命名为盲测。

## 1. 固定信息和评价合同

沿用前100条provided records的V/I/Q与point_mask；不输入SOH100、材料、温度、倍率、协议、来源ID。源SOH仅用于监督。原上游静态容量阈值影响phase mask的限制继续披露。

外层目标域固定为HUST、RWTH、ISU_ILCC、MATR。每折source是其余九来源，原train/validation电池身份、scaler、容量支持、128个101–5000整数query、dense插值和native评分均不变。`native = 0.8 + 0.2 * encoded`只在原评分接口使用。

source来源ID只用于训练批次的support/query分组，不进入模型forward。这里的query是**源训练的虚拟留出批次**，不是原source-validation，更不是outer-test。每次训练步中B来源对当前support步不可见，不等于它在整个训练历史中从未出现。

记录40/60/80为训练辅助前缀，部署与主要选模仍K100。时间单位不认证为物理循环。

## 2. 最近邻文献与迁移界限

1. Li et al., *Learning to Generalize: Meta-Learning for Domain Generalization*, AAAI 2018。方法正文将source拆为meta-train/meta-test，并评价一次source更新后的另一来源风险；Taylor展开联系到有符号梯度内积。
   - https://arxiv.org/html/1710.03463
   - https://ojs.aaai.org/index.php/AAAI/article/view/11596
2. Tan et al., *Forecasting battery degradation trajectory under domain shift with domain generalization*, Energy Storage Materials 72 (2024), 103725。MAGNet把MLDG和任务驱动DG用于电池容量/能量轨迹；原输入和输出协议并非本项目的严格VIQ-only四域LODO。
   - https://doi.org/10.1016/j.ensm.2024.103725
   - https://github.com/Ruifeng-Tan/MAGNet
   - 作者实现：`exp/exp_main.py`，训练入口`run_meta_weighted_NCA.py`。

本任务采用**条件于已编码特征的预测头二阶元梯度，编码器保持普通损失梯度**，不是全网络精确MLDG。没有目标域适应，没有测试时优化，没有换成MAGNet的容量/能量输入。论文级创新不能来自重新命名该已有原则。

## 3. 原预测函数及参数分块

保留原PM16构造和全部未训练张量身份：

`VIQ -> 局部Mamba -> 跨记录Mamba -> summary h[B,128] -> head -> SOH`。

头部参数phi恰包含：

|模块|参数|
|---|---:|
|condition_pool，128→64→16|9,296|
|state_projection，128→40→16|5,816|
|generator_f，16→32→32|1,600|
|anchor_head，32→32→1|1,089|
|decoder，16→64→1|1,152|
|合计|**18,953**|

其余theta为81,572个参数。模型总参数仍100,525，新增部署参数0。

头函数必须严格重用：

`c=condition_pool(h)`；`s=tanh(state_projection(h))`；
`lambda=softplus(raw_rate)+1e-4`；`mu=tanh(raw_mean)`；
`a=anchor_head([s,c])`；`tau=(query_record-K)/1000`；
`z=exp(-lambda*tau)*s-expm1(-lambda*tau)*mu`；
`yhat=a+decoder(z)-decoder(s)`。

起点和实际query不移动。不要改变query buffer或r16，不恢复观测器、PG或其proposal。

## 4. 唯一算法改动：训练中的虚拟预测头更新

### 4.1 原BOTH风险

保持主批32电池及原顺序。每个微批8电池按原先main K100后独立辅助K40/60/80的随机前向顺序执行。先取得全部预测以及各前缀的`summary`。

原损失：

`L_base = L_F100 + L_A100 + 0.25*(L_FK + L_AK)`。

各项仍以完整有效batch的原合法query/anchor数为分母。mask要在减法、平方前应用。短前缀future目标仍为原128个未来query，不读cutoff后的VIQ。

### 4.2 DOM与MIX的固定分组

- 保持原batch中32块电池，**不重新采样、不按来源等权取batch、不修改原基础风险权重**。
- DOM：在当前批次出现的来源中选一个作为B，其全部电池作为虚拟query；其余电池作为A。选择规则只读来源名称，不读标签值/误差：从当前fold固定排序的source列表的`successful_update % D`起循环，选择第一个本批出现且使A/B均非空的来源。
- MIX：在完全相同batch中使用与DOM相同的`|B|`，用专用CPU/NumPy RNG做均匀无放回划分；不按真实来源分组。它可能偶然来源互斥，也可能双方共享来源，均如实报告，不为追求特定结果重新抽样。
- 专用分组seed固定为`SeedSequence([training_seed,20261106,update,fold_index])`；不消耗训练Dropout随机流。
- 用两个分组各自A/B的未来合法支持判断本步可用性。如果任一分组的A或B没有未来合法监督，两个算法均跳过该步的元项，只运行原base更新；不重抽样，不丢弃原batch，不停止该训练。记录skip比例。
- 四域列表只用于fold配置；禁止用目标数据的样本、标签、长度或误差构造内层步骤。

### 4.3 内层一步

从**同一次普通前向**缓存`h_100.detach()`与`h_K.detach()`。只在元项中detach历史表示；原主目标不detach。

以A自己的合法支持计数归一化计算`L_A_inner(phi)`，仍保留BOTH四项和辅助权重0.25。计算：

`g_A = grad_phi L_A_inner(phi), create_graph=True`

`phi_fast = phi - 0.01 * g_A`。

这是不写回模型的**函数式虚拟SGD**，不调用真实optimizer.step，不写入AdamW状态，也不累积成测试时自适应参数。内层只一步，不增加clip、阻尼、归一化或超参数搜索。非有限值作为技术故障报告，不静默改学习率。

### 4.4 外层正目标与分母

`L_B_full(phi)`只保留B电池的损失分子，分母仍为**原完整batch**计数。其余A对应`L_A_full`，满足`L_A_full+L_B_full=L_base`。

用detached summaries计算两次同一头：

`L_meta = L_B_full(phi_fast; stopgrad(h)) - L_B_full(phi; stopgrad(h))`。

外层：

`L_total = L_base + L_meta`。

**减去的旧B项不能detach其head梯度。**它取消的是原head在B上的旧梯度，不取消encoder的原梯度。对于固定编码特征，head恰好优化非负目标：

`L_A_full(phi) + L_B_full(phi - 0.01*grad L_A_inner(phi))`。

该规范不是任意添加一个可无限增大的负损失。不得把`L_B_full`误换为以B自身数量归一化的另一目标，否则不再有上述替换关系。

theta只收到原L_base的一阶梯度；phi收到含Hessian-vector项的条件精确head梯度。请明确报告这项block-surrogate近似，不声称全网络精确MLDG，不自动改成FOMAML或把inner梯度detach。

alpha=0时，元项必须精确为0，函数与梯度恢复原PM16-BOTH。附带参考primitive只演示该元项，不替代仓库数据与模型集成。

### 4.5 可实现的内存流程

可沿原microbatch逐次对base反传，并保存detached summaries、掩码和标签；base图释放后重新在小head上形成元图，最后累计meta梯度。然后一次outer梯度裁剪和AdamW更新。由于meta特征已detach，不需要Mamba的二阶梯度，也不需要再次运行编码器。

不要把base梯度和meta梯度分别clip；合并后只执行原clip=1。不得对虚拟phi_fast做永久参数拷贝。

## 5. 数学动机及不保证的内容

固定h时，记`g_B=grad L_B_full`，一阶展开为：

`L_A_full + L_B_full(phi-alpha*g_A) = L_base - alpha*<g_B,g_A> + O(alpha^2)`。

若B风险局部有L-Lipschitz梯度，则：

`L_B(phi-alpha*g_A) <= L_B(phi) - alpha<g_B,g_A> + (L*alpha^2/2)||g_A||^2`。

与PG只压缩`||J delta||`不同，此处运算显式依赖**源域真实监督定义的风险方向**。但source域之间的迁移不保证未知target迁移；条件分布冲突、标签尺度差异、小来源不稳定和优化误差均可能使方法失败。source里的virtual B已在以往outer步骤出现，不是严格独立未见域测试。

## 6. 配置、预算与身份

两新臂都从原认证未训练PM16参数开始，不微调selected。两臂相同seed的所有初值相同。保持Linux/A6000、FP32、batch32/microbatch8、AdamW lr3e-4、weight_decay .01、无scheduler、原随机顺序、原早停和K100 point-MAPE选模。

- inner_lr=.01，inner_steps=1，replacement_weight=1。
- 每单元4000次真实成功AdamW更新上限；验证每100次；沿原1500后10次不改善的规则。
- 2新臂×4外折×2种子=**16次必执行新训练**。
- 真实成功更新总上限64,000；最多64,000次只在图中的虚拟SGD构造，单列，不能谎报成0计算。
- 原PM16复用8次，原A-Q复用8次；总32评价单元。
- 不授权第三种子、不授权内层步长网格、不自动增加其它骨干、Group DRO或新mask。
- 旧权重缺失不自动重训；新16次仍继续执行，缺少的参考明确NA，不据此无界暂停。

相同outer更新不等于同FLOPs；MIX与DOM必须匹配head元计算路径。分别记录编码前向、head前反向、标签重复访问、真实/虚拟步、内存和时间。两臂改变优化路径是实验本身，不冒充“只改变一个物理因果因素”。

## 7. 最小验收，不再创建无限审计阶段

1. 模型参数100525，phi18953，theta81572，公共原初始化和scaler身份一致。
2. 新context接口不改变原预测；cutoff后VIQ用NaN/大值扰动仍隔离；真实SOH从不进入forward。
3. A/B互斥，同尺寸MIX，outer目标来源永远不出现；原batch名单和dropout RNG不被分组消耗。
4. full-batch分母下A+B精确恢复base；无效标签NaN正确屏蔽。
5. alpha=0值和梯度恢复base；phi_fast不变更模型和Adam状态。
6. FP64小模型有限差分验证head二阶梯度；detached summaries无meta encoder二阶路径。
7. 真正GPU一次前反向有限性验收，只验梯度，不做真实数据优化更新。

这些通过后直接运行16个登记单元；不能以“等待source正交互”阻断本轮。附带CPU合成检查不是PCSA模型集成验收。

## 8. 有限机制记录

在每100次更新的登记训练batch上记录：
- g_A/g_B范数、内积与cosine；
- 未更新/虚拟更新后的B风险及差值；
- 虚拟步norm、meta head梯度对base head梯度的norm比例；
- 每个被留出来源的出现次数、未来支持和skip率；
- DOM/MIX的真实来源重叠率；
- head变化与真实预测误差分别报告，不把cosine变好等同于预测成功。

不新增目标梯度、不基于target做虚拟更新。所有source selected封存后统一评分outer target。原四域已有曝光这一事实保留。

## 9. 比较、统计与结果解释

唯一主比较：`R(META-MIX)-R(META-DOM)`，检验显式来源划分的作用。必要实用比较：DOM对原PM16；A-Q仅为已有竞争参考。DOM只胜MIX却输PM16，不视为实用方法。

沿原四域等权MAPE与native MAE/RMSE；报告每种子每域、电池等权、同电池近101–200/远501–1000、四次固定删域敏感性、成本。主bootstrap域内电池配对10000次、seed20261106、95%条件区间；其他比较为探索性。不要把56个source提供ID的191次context出现当独立样本。

不以单个“STOP/晋级”覆盖全部结果。结论应分别回答：
1. DOM是否优于同计算MIX？
2. 是否超过当前PM16？
3. source、两seed、多数域和近远端是否支持相同方向？
4. 观察到的是跨来源训练作用，还是普通额外head更新作用？
5. 结果是否足以支持下一项**具体**创新，而不是直接声称本轮已有原创Mamba？

资源参考可沿相对MAPE≥2%、native MAE改善≥0.0005、两seed同向、至少3域有利，但只供下一阶段投入讨论，不是中止本轮或改变阈值的理由。无论结果如何均完成16次，不自动启动后继试验。

## 10. 交付

代码、配置、测试、`SOURCE_EPISODE_COUNTS.csv`、`META_EFFECT_DIAGNOSTICS.csv`、训练台账、主表、逐域/逐种子/窗口结果、主区间与最终研究答复。私有数据、单电池预测和完整权重留在授权私有位置；GitHub只提交可分享代码、聚合结果和脱敏身份记录。

保留PG全部历史文件。本次任务必须以“实现+训练+评价+明确研究判断”完成，不能只交文献报告。也不得通过无限日志/审计/重跑替代这16个训练单元。
