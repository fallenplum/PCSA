# PCSA：有效多前缀方案的学习信号归因 V1

日期：2026-11-04  
仓库：`fallenplum/PCSA`  
基点：`773fed26fe08a7319b9d33636c7124a481d49753`  
建议分支：`codex/multiprefix-loss-attribution-v1`

## 0. 研究决定与本轮范围

上一轮多前缀确认已完成20次新训练、28个复用、48个核心评价单元。其有效结果必须保留：非共享观测器O-MULTI相对O-SINGLE的三种子四域宏MAPE从9.773476%降至9.324600%，相对下降约4.59%；相同训练下，O-MULTI对P-MULTI的四域平均改善约3.13%，但只在两个目标域全程占优，且部分域远端恶化。硬共享生成器此前未获支持的结论不变。

本轮不把新结果一律归为NO-GO，也不把它写成已完成的Mamba专属创新。O-MULTI作为有范围正信号的工作候选保留，P-MULTI作为重要同训练对照保留。

唯一问题：**多前缀收益主要依赖短前缀预测未来、额外历史起点监督，还是完整前缀重复训练/目标再加权？两个辅助目标是否有独立或联合贡献？**

本轮不提出新网络；只改变固定模型上的训练目标。新增24次，所有单元连续执行，不设置中途性能准入。复用16个已有匹配单元，形成5方法×4域×2种子=40个核心评价单元。旧三种子结果继续完整单列，不能拿两种子新表混排成三种子证据。

文件是待执行方案，不代表此处已运行新训练。不得购买新GPU或外部服务；沿用用户授权资源。

## 1. 必读与复用

读取：

- `report/multiprefix_signal_confirmation_v1/FINAL_RESEARCH_ANSWER.md`
- `report/multiprefix_signal_confirmation_v1/FINAL_EVIDENCE_REVIEW.md`
- `report/multiprefix_signal_confirmation_v1/FINAL_STATISTICAL_REVIEW.md`
- `report/multiprefix_signal_confirmation_v1/EXPERIMENT_LOCK.json`
- `results/multiprefix_signal_confirmation_v1/PRIMARY_RESULTS.csv` 及逐域、逐种子、同电池近远端表。
- `scripts/multiprefix_signal_confirmation/{model,train,common}.py`
- `scripts/state_dynamics_shared_flow/model.py`
- 既有selected、scaler、合法标签支持、源验证预测及私有索引。

优先复用当前已认证的O-SINGLE、O-MULTI的3407/2024结果。只核对必要的输入、配置和模型身份，不再进行全库清洗、温度材料元数据整理或重复全部旧状态诊断。

## 2. 固定信息与评价合同

部署始终只读取前100条provided records的VIQ及point_mask；无实测SOH、SOH100、温度、材料、倍率、协议、来源ID或未来长度输入。训练可使用源电池合法SOH标签作监督，不能把监督标签变成输入。

- RAW `[B,100,2,150,3]`，mask `[B,100,2,150]`。
- HUST/RWTH/ISU_ILCC/MATR四个原目标域；每折source仍为其余九来源。
- 原manifest、标准化、标签值、V1.1合法支持、容量起点支持不变。
- query为原 `round(linspace(101,5000,128))`；主评分仍为固定query插值，不改成直接在所有dense坐标调用新函数。
- 输出encoded；只有评分使用 `native=0.8+0.2*encoded`。
- K100为主任务；K40/60/80只是训练辅助。辅助未来监督同样只用原101–5000的128个节点，不增加41–100的新未来标签。
- provided record不冒称仪器物理循环；上游mask继承静态容量阈值的限制保留。
- target已开发曝光；两个新对照种子不是新的测试电池，不改称盲测。source191次出现仅56个提供ID。

## 3. 固定网络与初始化

全部新臂都使用当前非共享观测器：

`StateDynamicsFlow(backbone='M', shared=False, r=16)`。

实际构建可复用 `scripts/multiprefix_signal_confirmation/model.py::build('O-MULTI', seed)`，再用独立的训练臂字段分派损失。新臂名称不能进入参数初始化seed，禁止因此改变模型初值。

保留原局部Mamba、两层跨记录条件Mamba、theta_h/theta_f独立生成器、内容条件gain、r16状态、原decoder和学习anchor。不给网络增加新的参数、额外head或输入槽。

所有新臂从相应seed原初始化训练，不从selected微调；同seed三臂的state_dict名、初值和可训练参数量一致。整个模型的物理含义与可识别性不因此得到证明。

## 4. 精确损失定义

设 `F_K` 为只使用前K条VIQ预测原128个未来query的encoded masked MSE，`A_K` 为从同一前缀估计y_K的encoded masked MSE。未来query有效分母qden沿用原loss_mask，起点分母aden_K来自 `capacity_state[:,K-1]==1`。两项分别在完整有效batch上归一。

主损失：

`L0 = F_100(main) + A_100(main)`。

辅助权重固定 `alpha=0.25`。K按成功update零基索引轮换：`[40,60,80][update % 3]`。

|臂|目标|已有/新增|标签与输入解释|
|---|---|---|---|
|O-NONE|L0|复用O-SINGLE，两seed四折=8|只有K100监督|
|O-BOTH|L0+0.25*(F_K+A_K)|复用O-MULTI，两seed四折=8|当前已有效方案|
|O-AUX-FUTURE|L0+0.25*F_K|新增8|短前缀预测同一未来，不使用辅助y_K标签|
|O-AUX-ANCHOR|L0+0.25*A_K|新增8|短前缀仅估计起点，辅助未来误差不反传|
|O-REPEAT100|L0+0.25*(F_100(repeat)+A_100(repeat))|新增8|第二次完整K100随机前向，不提供新标签/短前缀|

### 4.1 O-AUX-FUTURE

辅助调用原模型 `cutoff=K`，只取query损失；辅助anchor虽然由原forward返回，但不得计算其标签误差或让其参与额外loss。不得加载y_K或capacity_state_K来构造辅助输入、权重、过滤样本或分母。保留K100的anchor损失。

这里未来损失仍可以通过模型的学习anchor路径产生梯度；“没有辅助anchor监督”不等于“anchor_head没有梯度”。

### 4.2 O-AUX-ANCHOR

辅助调用原模型 `cutoff=K`，只取合法起点loss。原forward可正常计算queries，但不把它们detach后重定义为新预测器，不从辅助future构造loss；K100未来损失保持。

这个辅助项会经state和c回传到编码器、历史生成器及gain，因此它检验的是起点监督的训练作用，不是只更新最后一个标量bias。若某batch没有合法y_K，辅助项为可微零，不删除该batch或电池。

### 4.3 O-REPEAT100

每个batch先执行主K100前向，再独立执行一次K100前向，使用相同未来和y100标签、正常独立dropout。不得把第一次输出张量复用成第二次输出，也不得直接用1.25乘第一次loss替代。

此对照匹配了“第二个随机前向、重复标签访问及公共目标再加权”的部分作用。**它不是纯FLOPs或纯训练时长的因果控制。** dropout、梯度方差、loss总尺度会变化，且K100比短K辅助计算量不同。应称“完整前缀重复/再加权控制”。不擅自除以1.25或改学习率以修正尺度，因为那将引入另一个配置。

### 4.4 共同实现约束

- 辅助K进入任何特征或条件计算之前截断；不能用c100推导短前缀theta。
- qden和aden分别按实际合法支持求和，NaN在减法平方前屏蔽。
- 不用辅助起点是否合法决定未来loss是否参与。
- 每个batch只有一次AdamW step；先累加主/辅损失梯度，再clip和step。
- 不修改起点/未来公共尺度，不加其它正则、梯度手术或一致性损失。
- F/A两臂的总loss分量与梯度尺度不同，这是登记的损失干预；不能把全部收益宣称为唯一的物理信息因果作用。

## 5. 有限实现验收

只做新增loss选择器需要的合成测试：

1. 同seed各臂的网络初值逐项相同，新参数数为0。
2. K100与既有O模型前向一致；K后raw/mask变化不能影响短前缀前向。
3. F-only中修改辅助y_K不影响损失/梯度；K100 y100仍正常监督。
4. A-only中修改辅助未来标签不影响辅助损失；不得错误修改主loss未来标签。
5. 正常REPEAT100确有第二次forward及其随机性；eval下两个K100输出相同。
6. 掩码外NaN不污染loss；无合法辅助anchor为零；微批梯度与完整batch分母一致。
7. 不按target指标修复模型；工程错误只修复接口并保留错误记录。

不使用真实电池做反复debug拟合；数值验收不能被报告为模型有效性证明。

## 6. 注册矩阵与预算

新臂3个×4折×seeds[3407,2024]，**24个新增训练**，全部必执行。复用O-NONE/O-BOTH的16个匹配单元，总核心单元40。

不补seed42，是因为其已用于发现；本轮主要机制比较使用两个已预定确认种子。两种子仍不是新的数据确认，且原三种子完整正结果继续保留，不挑掉seed42改写历史。

配置严格沿用最近一轮：FP32、AdamW lr3e-4、wd0.01、有效batch32、clip1；最大4000成功updates，每100成功updates来源验证；1500处重置stale、随后10次无改善早停。保留update100以来最优模型。新成功update上限96000。

主选模仍是K100 source-validation全程点加权native MAPE。不要用辅助loss、某一目标域、早期/远端最优结果或不同权重替换选模。

所有新source选模封存后再统一评分target。已经存在的target结果属于历史研发曝光，不能装作本轮从未看过。

同一成功更新数不等于相同FLOPs、训练墙时或标签访问。记录主/辅前向数、合法标签重复访问量、样本呈现、updates、所选update、预算边界和实际计算。A-only反传路径较短，不能靠无效计算假装完全等计算。

不新购资源、不改变授权并发；保存selected/resume、optimizer/RNG、batch进度避免重复训练。只做必要身份验证，不无限膨胀逐步哈希和诊断开销。

## 7. 必须交付的对比与解释

令R_ab对应是否加入F_K和A_K，O-NONE=00、F-only=10、A-only=01、O-BOTH=11。

主要对比：

- `G_F_given_A = R_01 - R_11`：已有短起点监督时，额外短前缀未来预测的作用。
- `G_A_given_F = R_10 - R_11`：已有短前缀未来预测时，额外起点监督的作用。
- `G_vs_repeat = R_repeat - R_11`：完整方案相对完整前缀重复/再加权的增量。

辅助对比：R00−R10、R00−R01、R00−Rrepeat，以及交互

`I_FA = R10 + R01 - R00 - R11`。

正交互仅说明固定模型、优化及数据条件下联合改善超过两个单独改善之和；不能直接等同物理机理或Mamba专属协同。

所有比较先同电池平均相同种子风险，再来源等权；不得用预测ensemble替代。主指标仍是全程MAPE，native MAE/RMSE、每域/每seed、电池等权、逐电池改善比例全部报告。

三个主要MAPE比较如给家族推断，使用各98.333333%域内配对电池bootstrap区间（10000次），对三个MAPE对比作Bonferroni的95%名义家族控制；MAE95%和其它对比只作点对点描述，不冒称全指标共同覆盖。全部区间仍条件于固定四域和固定训练，不能覆盖未知域或完整优化随机性。不要将source191次出现独立bootstrap。

不因p值或一个宏阈值把所有子结果合并成“全有用/全没用”。未检出差异不等于严格等价；如未预登记等价检验，不使用“两个目标完全等效”。

### 逐域、逐时距限制

- near101–200、far501–1000，保留同电池交集和各域支持。
- 本轮必须逐域明确标出相对恶化超过5%的窗口，同时给绝对native误差变化。
- 旧方案的窗口安全是域等权汇总，不能回溯改成逐域门槛；本轮新增逐域安全检查标为新登记的主张限制。
- 继续报告完整四次删域敏感性，不以其删除RWTH或ISU。
- 水平/centered MSE可直接从预测复算，不等同anchor因果分解。
- 不按dataset标签选择不同模型、不同辅助权重、不同截止点或不同损失。

## 8. 什么结果对应什么下一步

1. F-only保留主要收益、加入A没有稳定额外收益：支持短前缀未来预测学习，不能将收益归给额外历史SOH监督；仍须对REPEAT比较。
2. A-only保留主要收益：重点是受限信号下的起点/状态监督，不能写已证明更强长期动力学。
3. F和A联合明显优于各自单独并超过REPEAT：有理由研究两项任务如何协作，但普通加权loss本身不是原创贡献。
4. REPEAT达到接近或更好结果：保留有效预测器，但多前缀专属必要性减弱；不自动再加网络救援。
5. 平均收益伴随ISU或某域远端风险：报告范围，不把平均下降说成完整轨迹各部分同步改善。

本轮不依据已暴露target自动删loss、选最终模型或启动新的高级网络。结果可用于下一项研究的假设形成；正式方法选择首先依赖source证据，同时完整报告target反例。

上一轮O-MULTI的正向结果不会因为某项组件消融未通过而被否定；硬共享的旧负结果也不被重新解释成正向。

## 9. 文献定位与数学注意事项

已核对原始文献：

- TimesFM，ICML2024，第4节和第5节：训练时多个上下文长度预测、patch masking。原文：`https://arxiv.org/html/2310.10688v4`；会议页：`https://proceedings.mlr.press/v235/das24c.html`。
- BatteryMFormer，KDD2026，附录C.1：S≤100前缀、零填充和mask；该描述不等于本项目相同的40/60/80双目标loss。原文：`https://arxiv.org/html/2605.27044v2#A3.SS1`。
- ORBIT/Falcon-2.0，2026技术报告，第4.3节：联合采样不同context/horizon是已有训练机制；不得写成首次多前缀。原文：`https://arxiv.org/html/2608.13262v1`。

本轮仍是研究贡献归因，不称新算法已证明。不同前缀拥有不同信息；不要直接加入短前缀预测必须逐电池等于长前缀预测的约束。平方风险下的条件均值满足的是塔式期望关系，而非每个样本的后验值相等。未来如研究预测一致性，必须重新说明其统计假设与因果边界。

## 10. 交付与执行完成定义

新增目录：

- `scripts/multiprefix_loss_attribution/`
- `report/multiprefix_loss_attribution_v1/`
- `results/multiprefix_loss_attribution_v1/`

交付：冻结配置、24条ledger、16个复用身份、source选模封存、40个核心结果、逐域逐seed、三个主要对比、联合交互、同电池时距风险、loss组件梯度验收、成本、最终研究答复。

只发布代码、配置与聚合；原始数据、单电池预测、权重、凭证及私有绝对路径留在授权本地。正确保存完整可复算结果，不以生成大量审计脚本代替训练或科学结论。

执行应连续完成实现验收、24个新训练、统一评分与研究答复，不在接口准备或第一个seed结束时停下来。也不自动扩充seed、架构、损失或超参。资源故障按真实状态报告并保存可恢复轨迹，不重复已完成训练。

## 11. 可直接交给Codex的指令

从773fed26fe08a7319b9d33636c7124a481d49753建立独立分支。保留O-MULTI三种子正结果和旧硬共享负结论，只实现损失分派。以相同O-MULTI网络分别训练短前缀future-only、anchor-only及重复K100控制；seeds3407/2024、原四折，共24个新训练，复用16个现有对照。保持原输入、标签、query、r16、权重0.25与更新预算。不添加新网络或元数据，不依据target选项，不在中间阶段停止。交付组件作用、联合交互、域/时距代价及明确研究决定。
