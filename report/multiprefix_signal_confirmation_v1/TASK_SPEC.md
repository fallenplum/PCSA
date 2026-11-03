# PCSA：多前缀正信号接续与匹配确认 V1

日期：2026-11-03
建议分支：`codex/multiprefix-signal-confirmation-v1`
基点：`cbc5399b4471bee8484879809afe8375c0e00051`
仓库：`fallenplum/PCSA`

## 0. 本轮研究决定

SD-Flow V1 已完成全部88次新增训练、12个复用单元。不得重新执行该矩阵，也不得改写其“硬共享生成器没有达到预登记机制标准”的结论。

本接续选择的唯一主线是：**非共享观测器 T-MULTI-U 的多前缀训练收益是否可重复；相同训练也给普通 pooled Mamba+Flow 后，是否还需要观测器结构？**

选择依据不仅是已曝光目标成绩：seed42 的 source 宏MAPE从C-MU的2.004013%降至T-MULTI-U的1.867410%，native MAE从0.01780007降至0.01659272。目标宏MAPE从9.290256%降至9.038078%。这些是单seed开发信号，不是独立确认。不能将已有目标曝光抹去。

本轮不组合fixedgain、r64、多前缀或其它模块寻找最好结果，不恢复EPO/Carry/QSR，不提出“多前缀训练是原创算法”。

**执行范围：20个新增训练；所有单元均必执行，不设跑到一半的性能准入。** 完成实现、训练、source选模、统一评分和结论。工程错误修复不等于变更科学配置。没有新增GPU购买或外部服务授权。

## 1. 必读与必须复用的既有工件

- `report/state_dynamics_shared_flow_v1/FINAL_EVIDENCE_REVIEW.md`
- `report/state_dynamics_shared_flow_v1/FINAL_RESEARCH_DECISION.md`
- `report/state_dynamics_shared_flow_v1/EXPERIMENT_LOCK.json`
- `report/state_dynamics_shared_flow_v1/TASK_SPEC.md`
- `results/state_dynamics_shared_flow_v1/{PRIMARY_RESULTS,PER_SEED,MULTICUTOFF_CONTROLS,TRAINING_LEDGER}.csv`
- `scripts/state_dynamics_shared_flow/{model,train,common}.py`
- `scripts/signal_only_4lodo_epo/model.py`
- `scripts/mamba_flow_fair_confirmation/{train,models}.py`
- 既有私有交付索引、selected权重、验证/目标预测、scaler、输入和标签支持身份。

只做新接口所需的有限检查，不重做全库清洗、材料/温度整理或旧目标支持审计。原始私有电池数据、逐电池预测及权重不推送到GitHub。

## 2. 固定任务及数据合同

部署输入仍只有前100条provided records的规范化VIQ与point_mask。无实测SOH、真实SOH100、额定容量、材料、温度、倍率、协议、来源ID、未来寿命输入。

不把provided record坐标称为已经认证的物理循环；沿用上游相位mask含静态额定容量阈值的已知限制，不宣称全加工链完全无元数据。

四个target：HUST、RWTH、ISU_ILCC、MATR。每折source池为其余九来源。所有名单、原标签数值、合法容量支持、source-train scaler、128固定query及插值评分都不变。

- RAW `[B,100,2,150,3]`，point mask `[B,100,2,150]`。
- 主任务K=100，query为原 `round(linspace(101,5000,128))`。
- 所有预测输出encoded，评分时才用 `native=0.8+0.2*encoded`。
- source-validation 191次出现仅56个不同提供ID，不当作独立样本。
- target337条目及四个来源已经历史曝光；新seed不是新测试电池，也不消除模型选择偏差。
- 推理不进行输出clipping、域偏移校准、dataset路由或以真EOL改变查询坐标。

## 3. 主矩阵：结构 × 训练策略

|模型|结构|训练|已有可复用|新增|
|---|---|---|---:|---:|
|P-SINGLE|原C0 pooled Mamba+Flow|仅K100|三seed×四折=12|0|
|O-SINGLE|原C-MU非共享观测器|仅K100|三seed×四折=12|0|
|O-MULTI|原T-MULTI-U，r16|K100+辅助K40/60/80|seed42×四折=4|seed3407/2024×四折=8|
|P-MULTI|原C0加非参数可变起点接口|同O-MULTI|0|seed42/3407/2024×四折=12|
|合计|||28|**20**|

最终48个核心评价单元，其中20个新增。已有C-MS三seed、CP/BMF三seed仅作为同合同历史/竞争力参考，不因本轮重新训练。

所有新单元都从相应seed初始化训练，不从旧selected继续finetune；除O-MULTI seed42复用外，不用旧多前缀结果初始化新seed。不得增加seed、核、门控、宽度或组合变体。

## 4. O-MULTI：精确复现已存在的正信号

直接复用 `StateDynamicsFlow(backbone='M', shared=False, r=16)` 与已有 `T-MULTI-U` 构建及初始化规则。

不修改generator_h/generator_f、gain、rate初始化、mu约束、状态读出或学习起点。两个generator是独立可学习参数，不绑定，不加参数相等或latent equality损失。

训练每次成功update固定轮换Kaux=40,60,80，沿用原次序：

`Kaux = [40,60,80][successful_update_index % 3]`

`L = L_100 + 0.25*L_Kaux`

每项包含encoded future query MSE与合法encoded anchor MSE，系数各1、分母各自按有效batch合法支持计算。辅助query仍为原101–5000节点，不引入41–100等新的future query；额外历史标签访问仅为K40/60/80合法起点监督，必须单列数量。

Kaux前向须在所有分支进入之前屏蔽Kaux之后的raw/mask，重新计算c、theta_h、theta_f、state及anchor，不能用c100做短前缀预测。scaler仍沿用每折source-train统计，不按cutoff重新拟合。

## 5. P-MULTI：给原 pooled Flow 同样的训练机会

原C0只定义K100时间原点；需要一个**不增加可学习参数**的cutoff适配器。不能只遮挡输入却仍把未来时间原点固定100。

部署/训练包装签名：`forward(raw, point_mask, query_records=None, cutoff=100)`。

1. cutoff只允许40/60/80/100；RAW始终保留100槽形状。
2. 在调用原C0任何前端之前，将记录索引>=cutoff的raw与mask都置零。
3. 保留原局部Mamba、跨记录Mamba、mean/last pooling、参数生成器、学习截距和读出网络；不增加cutoff embedding或新参数。
4. 实际查询为n，传给旧C0的内部查询为 `n_internal = 100 + (n-cutoff)`，故旧Flow内部tau恰好等于 `(n-cutoff)/1000`。
5. 标签、mask、归档与评分仍使用实际n，不随内部坐标移动。辅助最大内部查询可大于5000；它只是数学时间平移，不查阅更后面的真实标签，不clip回5000。
6. 学习截距被解释为当前允许前缀末端K的模型估计；仅source训练使用真实yK监督。查询实际n=K时，内部n=100，输出必须等于学习截距。
7. K100下，模型名和包装之外的state_dict、参数初值、前向、梯度、query坐标均与原C0完全等价。

伪代码：

```python
allowed = arange(100) < cutoff
masked_support = point_mask & allowed[None, :, None, None]
masked_raw = where(masked_support[..., None], raw, 0.)
actual_queries = original_query if query_records is None else query_records
internal_queries = actual_queries + (100 - cutoff)
out = original_c0(masked_raw, masked_support, query_cycles=internal_queries)
# out.queries对应actual_queries，不对应内部平移后的标签索引
```

P-MULTI与O-MULTI使用完全相同的cutoff次序、未来query标签、合法历史anchor标签、辅助权重和source-only选模。该适配没有新参数，但推广了C0训练时的时间原点，需明确披露，不能伪称零实现差别。

## 6. 合成验收：只检查新增接口，不再展开全面审计

- K100包装与原C0非零读出下预测/输入梯度/参数梯度等价。
- Kaux后任意数据改动、增加SOH/metadata字段均不影响对应前向。
- Kaux实际n=K返回学习起点；实际n=101/5000的内部时间准确；标签索引未移动。
- 全缺失、部分缺失、mask外NaN均有限；合法输入NaN应拒绝。
- 两模型多前缀loss使用相同未来点与起点合法支持，NaN在减法平方前清洗。
- microbatch梯度累加与完整batch等价；额外前向/标签访问按实际记录。
- O-MULTI相同seed初始化与旧T-MULTI-U逐参数一致；不因新路径名重置随机初始化规则。
- 旧单前缀/多前缀selected的复用有SHA、scaler与支持身份核对，不能把不同环境输出近似相同当逐位一致。

这些是数值验收，不是真实数据debug训练。正确性失败才修复局部接口，不根据实际MAE调模型。

## 7. 训练配置及预算

沿用SD-Flow/FAIR的核心配置：FP32、AdamW、lr3e-4、weight_decay0.01、有效batch32、clip1、最多4000次成功更新、每100次成功更新完整source验证；1500处重置早停计数，随后10次不改善停止。保留update100以来最优checkpoint，不只选择1500以后的checkpoint。

选模继续使用原K100 source-validation全程点加权native MAPE，不改成多cutoff平均或target分数。主报告同时给原宏指标。

- 新增唯一训练轨迹20条，成功更新总上限80000。
- 全部单元必执行，不因首seed方向不好取消其它seed。
- 相同更新上限不等于相同计算：多前缀增加一次前向/反向和额外标签监督。报告两类模型的update、输入呈现量、cutoff次数、合法标签点数、GPU时间与显存。
- 不同时新增“加长单前缀训练”对照；因此本轮识别的是注册多前缀训练方案的总效应，不能单独归因于mask增强、额外计算或历史标签中的某一项。
- 不新建云GPU或购买额度；沿用用户已经授权的执行环境和并行约束。缺少授权资源时准确报告，不声称已训练。
- 保存selected、resume、optimizer/RNG、数据顺序和成功更新计数，避免中断重复拟合。无需为每项常规统计无限追加哈希或前向。

## 8. 完整评估与证据等级

所有20个新source选模封存后，统一评价四个历史target。不得看某折新增target结果后改余下配置。

### 两个主要对比

- `G_O = R(O-SINGLE) - R(O-MULTI)`：多前缀对非共享观测器的增益。
- `G_P = R(P-SINGLE) - R(P-MULTI)`：相同训练对pooled Flow的增益。

同时报告：

- `R(P-MULTI)-R(O-MULTI)`：在同样多前缀监督下，观测器是否仍有实用增量。
- `I = G_O-G_P`：训练策略与模型结构的交互；只作探索性，不单凭正交互宣称新机制。

使用所有42/3407/2024种子，先平均同电池的seed风险，不进行预测集成。已用于发现的seed42与新补的3407/2024分别列出，不挑除不利seed。

必须报告：四域等权MAPE、native MAE/RMSE、每域每seed、电池等权敏感性、逐电池改善率、全部四次删域敏感性；近101–200、中201–500、远501–1000及同电池近远交集，尾段有支持数量。主目标K100不改变，短cutoff只为辅助。

两个主要对比的target配对bootstrap用固定域内电池10000次，保留种子/方法配对，每项97.5%区间；它条件于固定四域，不能代表所有新来源或训练随机性。source如给区间，必须按56个不同ID联合聚类各context/seed；不把191次出现独立抽样。

建议保持旧实用性判据作为结果分类，而不是把所有结果压成一个STOP：相对MAPE下降2%、native MAE下降0.0005、三个seed整体方向一致、至少3/4域改善、无域或同电池窗口超过5%的系统恶化。未完全满足时可报告平均增益及风险，不自动等同“毫无信号”。这些是资源/主张标准，不是自然定律。

## 9. 不增加训练的必要分析

无需重复9591次旧诊断。每个主要新增selected只进行：

- 核对源验证风险与已有归档评分；K100正常预测作为正式结果。
- 利用已有预测计算水平/去均值残余MSE，明确水平不是起点误差。
- 记录非共享theta_h/theta_f的来源内变化及不同cutoff下的预测变化；不强制它们相等，不声称唯一物理状态。
- 保留MATR、ISU及HUST/RWTH方向反转，不按来源名称选模型。

不得追加参数置换、mask搜索或生成有利样本图来选新结构。

## 10. 结束时要交付的研究判断

执行状态与科学判断分开：

1. `EXECUTION_STATUS`：20条新增是否完成；复用了哪些旧结果。
2. `MULTIPREFIX_REPRODUCIBILITY`：原T-MULTI-U正信号在补充种子下是否保留。
3. `OBSERVER_INCREMENT_OVER_POOLED`：同样训练后是否仍超过pooled Flow。
4. `DOMAIN_RISK_SCOPE`：哪些来源/窗口获益，哪些恶化，是否只是加权排序。
5. `SHARING_CLAIM`：历史SD-Flow硬共享NO-GO保持，不被多前缀收益倒写为共享成功。

解释矩阵：

- 两模型多前缀都相似改善：主要支持通用训练改进，保留简单有效预测器，不将其包装为观测器或Mamba专属创新。
- O-MULTI在两个新增seed也改善，并优于P-MULTI及强参考：得到值得继续的观测器—训练交互证据，但额外监督/模型变动仍需披露，尚非物理辨识。
- pooled多前缀同样好或更强：保留pooled路径，放弃为复杂观测器强造必要性。
- 初步收益未复现：接受该开发线索不稳，不再加seed或叠fixedgain/r64救援。
- 平均改善但域风险明显：报告有范围收益，不改主权重或偷偷路由。

本任务完成后要形成可用的结果主表与清晰决定，不停在“准备好了”；也不承诺无论结果如何自动发明新网络。

## 11. 文件与引用

新增目录：

- `scripts/multiprefix_signal_confirmation/`
- `report/multiprefix_signal_confirmation_v1/`
- `results/multiprefix_signal_confirmation_v1/`

至少交付：LOCK、注册矩阵、初始化/复用身份、20条ledger、源选模封存、四方法三种子结果、两项主要比较、结构交互、域风险、成本和最终研究答复。旧88次实验及旧报告不修改。

文献核对（仅作为定位，不宣称新方法已经由这些文献证明）：

- RKN / ICML2019：https://proceedings.mlr.press/v97/becker19a.html 。观测更新和潜在传播已有先例。
- Li等 / Applied Energy2025：https://doi.org/10.1016/j.apenergy.2025.125703 。早期特征—退化参数—整条轨迹联合学习已有先例。
- BatteryMFormer / KDD2026，附录C.1：https://arxiv.org/html/2605.27044v2#A3.SS1 。已有S≤100可变前缀处理；该段不等于证明使用了本项目完全相同的40/60/80辅助目标。

下一步优先验证已有正信号，不再把“共享参数”或“多前缀训练”直接命名为原创贡献。

## 12. 可直接给Codex的指令

从cbc5399b4471bee8484879809afe8375c0e00051创建独立分支。按本任务完成20个新增训练：8个原T-MULTI-U补种子，12个原C0的无新增参数多前缀适配。复用已完成的28个对照单元。严格保持VIQ-only和四LODO，完成有限接口验收后直接训练，封存全部source选择后统一评分。不要恢复硬共享、EPO、Carry、QSR，不组合fixedgain/r64，不新增超参或数据划分。交付三种子复验、普通pooled对照和明确研究决定，不停在中间准备阶段。
