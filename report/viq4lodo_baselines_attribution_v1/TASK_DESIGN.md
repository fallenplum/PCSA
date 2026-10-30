# PCSA：严格 VIQ 四域 LODO 的强基线与误差归因闭环 V1

版本：2026-10-30。依据提交：`fallenplum/PCSA@27d8ad057d5b92a10103f96ea3d6f48a2609e4ee`。

## 0. 工作性质与明确决定

这是上一轮 EPO 结束后的建议接续任务，不是已经完成的实验报告。固定任务不变：最早100条提供记录的V/I/Q与合法观测支持，预测未来容量保持率轨迹；四个目标来源 HUST、RWTH、ISU_ILCC、MATR，每折训练/验证来自其余九个来源。

停止当前 EPO 算子扩展，不新增签名阶数、生成元尺度搜索、旋转块、状态维度、神经骨干或物理损失。不恢复 QSR、Carry、D/H，不更换划分，不用真实 SOH100 恢复输入锚定。完整 EPO 在本轮没有通过预登记的独立机制检验，这一结论不被后续诊断覆盖。

本次连续完成：已有模型的冻结权重误差归因 + 两个已存在强基线的同信息适配训练 + 统一评价。新增神经训练最多8个，新增Ridge训练0个。不是全库数据审计，也不在完成准备后再次等待指令。若存在具体工程阻塞，保存其范围并继续不受影响的工作，不虚构完成。

## 1. 已完成的事实，不要重新训练验证

20/20个EPO对照训练、8/8个Ridge网格已完成，单种子42，累计39,540次更新。24次条件确认没有获准；旧六baseline的严格同信息适配没有运行。

目标四域等权、逐电池宏结果：

| 模型 | MAPE % | native MAE |
|---|---:|---:|
| B0 | 9.864475295564223 | 0.09165041302160891 |
| B1 | 9.420602449854151 | 0.08854084522172662 |
| B2 | 10.36485711632642 | 0.09724701071602714 |
| B3 | 10.35774465671754 | 0.09718186914535423 |
| B4 | 10.357746110167028 | 0.0971818809259663 |

B3与B4目标MAE差约1.18e-8，不能解释为有效提升。B1在目标域均值上最好，但source-validation均值不如B0；本任务同时保留两者，不按照目标结果宣布B1为新正式赢家。ISU_ILCC-B1达到250epoch上限，selected239；这一预算限制如实保留，不自动续训。

已核对资料：
- `report/signal_only_4lodo_epo_v1/RESEARCH_FINDINGS.md`
- `report/signal_only_4lodo_epo_v1/MAIN_REPORT.md`
- `report/signal_only_4lodo_epo_v1/DATA_INTERFACE_REVIEW.md`
- `report/signal_only_4lodo_epo_v1/EXECUTION_CLARIFICATIONS.md`
- `report/signal_only_4lodo_epo_v1/BASELINE_REUSE_STATUS.csv`
- `report/signal_only_4lodo_epo_v1/INDEPENDENT_MODEL_REVIEW.md`
- `results/signal_only_4lodo_epo_v1/FINAL_SCIENTIFIC_REVIEW.json`
- `scripts/signal_only_4lodo_epo/model.py`

## 2. 不变的数据、输入和评价合同

复用本轮冻结工件及SHA，不生成新split：

| 目标 | 训练电池 | 验证电池 | 目标电池 |
|---|---:|---:|---:|
| HUST | 480 | 52 | 44 |
| RWTH | 477 | 51 | 48 |
| ISU_ILCC | 392 | 42 | 142 |
| MATR | 427 | 46 | 103 |

输入只读相同记录局部VIQ与point_valid。模型不读SOH序列、SOH100、额定容量、材料、温度、倍率、protocol、dataset ID或未来信息。source-train scaler、原标签数值、native转换、合法容量观测支持和固定query保持一致。

上游相位支持继承静态额定容量阈值，是已有加工边界；不把“模型无元数据输入”夸大成“全部原始加工从未使用元数据”。K100是provided records，不改名为已认证物理循环。

source选模沿用本轮K100全未来点加权native MAPE；正式主表仍为逐电池宏MAPE再四域等权，附native MAE/RMSE。不得用新诊断去改选模指标、评分mask或候选超参数。

本轮目标域已有历史开发曝光，不能称新盲测。source-validation191次出现来自56个不同提供ID，四context不是独立样本；bootstrap或相关性计算不得把重复出现当新增电池。

## 3. P0-A：从保存模型分离起点误差和后续变化误差（零训练）

### 3.1 为什么需要这项分解

旧实验通常使用观测SOH100；本轮采用学习截距。全轨迹有符号偏差不等于起点误差：偏差也可能来自未来残差。不能根据HUST/MATR偏差方向就宣布缺少anchor是唯一原因。

对已有B0、B1、B3、B4四种模型的四fold selected权重，读取原预测与模型返回的 `anchor`。如原预测未保存anchor，使用同一合法前缀，eval模式直接查询n=100获得；不读取真实anchor作为输入。禁止优化器更新或新checkpoint选择。

只在现有capacity_state认证SOH100合法的电池上定义：

- a_b = 真实source或评分标签SOH100；仅在评价函数使用。
- a_hat_b = 模型输出的学习截距。
- d_hat_b(t) = y_hat_b(t) - a_hat_b。
- d_b(t) = y_b(t) - a_b。
- e_a = a_hat_b - a_b。
- e_d(t) = d_hat_b(t) - d_b(t)。

核验逐点恒等式：

    y_hat_b(t)-y_b(t) = e_a + e_d(t)

并报告每电池：

    MSE_total = e_a^2 + 2*e_a*mean(e_d) + mean(e_d^2)

此为MSE恒等式，不能套用到MAE或宏RMSE的平方。交叉项可能为负；误差抵消可能使修正起点后反而更差。

### 3.2 固定权重起点替换，仅为诊断

    y_hat_oracle(t) = y_hat_b(t) - a_hat_b + a_b

比较原预测和上述替换后的全程、近端101–200、远端501–1000的风险。明确标注 `LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE`。它不进入正式模型排行榜，不用于选模型，不是可实现的性能上界，也不保证风险必然下降。

SOH100不支持的电池：仍保留在原主表，诊断记NA；原预测与oracle只在相同合法子集上比较，报告覆盖数量。不使用插补起点补足队列。

SOURCE_VAL为主要解释数据。已有TARGET_TEST只能作为单列的历史暴露描述，不能据其指定域专属offset或条件门控。

交付 `ANCHOR_INCREMENT_DECOMPOSITION.csv`、`FROZEN_ANCHOR_INTERVENTION.csv`、逐域与覆盖说明。保留原预测身份和前向次数。

## 4. P0-B：记录已训练EPO是否实际利用二阶通路（零训练）

只使用现有B3 selected模型及source-train/source-validation输入。无需新的数据审计或参数扫描。

依据源码：

    Omega1 = sum(delta_x_r * G_r)
    Omega2 = sum(A_rs * [G_s,G_r])

记录原始及已训练G范数、局部delta/area范数、Omega1与Omega2的Frobenius范数。分别报告分位数和绝对值，不仅报告除以近零分母的比例。

同时记录同一token、同一门控下：

    ||exp(-qI+Omega1+Omega2) - exp(-qI+Omega1)||_F

以及读出前的state项与D*x旁路范数。只对给定实际输入报告分布，不据此声称物理可解释性。

在冻结B3的权重下，临时关闭Omega2但保留完整面积token，复算source-validation预测差和风险差。这与重新训练的B4是不同问题：前者描述已训练模型的使用情况，后者是学习算法对照。两者都保留，不互相替代。

数学注意：若G_r=epsilon*Gbar_r，一阶转移项为O(epsilon)，面积对易子项为O(epsilon^2)。源码初始化条目std=.02；这提供一个待核实的尺度解释，不足以断言训练后也是小量，更不授权把G放大若干倍重新训练。

不增加生成元初始化、面积放大、重新标准化、lambda或谱的搜索。无论测得机制使用强弱，原EPO不晋级结论均保留。只用这一结果区分“理论通路存在”与“实际形成有用贡献”。

交付 `EPO_ACTIVATION_SUMMARY.csv` 与 `FROZEN_AREA_INTERVENTION.csv`。

## 5. P1：补齐最小同信息强基线，最多8个神经训练

本轮不把历史SOH输入模型硬称为公平对照。也不立即重跑所有六baseline。

固定两种已有模型：

| 模型 | 信息条件 | fold | seed | 新fit数 |
|---|---|---|---|---:|
| CPTransformer-VIQ | 本轮相同VIQ与支持，无真实SOH | 四个固定LODO | 42 | 4 |
| BatteryMFormer-VIQ | 本轮相同VIQ与支持，无SOH/cycle_features/外部metadata | 四个固定LODO | 42 | 4 |

这两者是原基线的明示适配版本，不宣称完整复现原论文全部输入设置。保留原模型架构主体和原轨迹输出头，不为了公平把它们都改成新Flow模型；对比的是同部署信息下的端到端方法，不是单层因果消融。

### 5.1 接口要求

- 采用当前未变更的record-local输入和每fold scaler；旧归一化、旧曲线缓存和旧权重不可直接复用。
- 所有额外SOH/cycle_features或metadata输入在取数层就不加载，适配器提供明确常量空通道或删除不可用分支。选择最小代码变更，在训练前写出并冻结；不以真实SOH计算“占位”或提供missing模式标签。
- 确实可由VIQ确定性计算的原内部操作可保留，但不得调用额定容量、DoD或未来统计。不能把重采样下标改称真实SOC。
- 若原方法使用source未来轨迹作为训练期auxiliary/memory监督，可以保留其原定义，但memory与所有统计只来自本fold source-train；验证和目标future不能进入任何可训练/可检索库。
- 未来预测坐标、encoded/native转换要通过合成索引测试。真实EOL和目标有效长度只用于loss/score，不能进入query或预测长度参数。
- 原输出头保留其全部已定义未来输出。用于主监督的未来query及标签mask与本轮一致；预测n=100用于与本轮相同的起点辅助监督。若原头没有n=100输出，加入最小独立截距监督头；不得以该预测值替换真实数据输入。披露这一适配及参数量。
- 区分原基线自有auxiliary与新增公共起点监督。公共起点项权重1、native尺度、合法起点mask一致。主未来监督同为本轮query MSE；不得以未来真实观测teacher-forcing进入encoder。
- 不替换测试输出为oracle，不增加裁剪、后验偏移、单调投影或按dataset选模型。

### 5.2 配置与预算

读取并固定本分支 `configs/baselines.json` 的每模型配置和原适配runner；先将实际最终配置写入新LOCK并计算SHA，再进行任何真实训练。CPTransformer保留原250epoch/patience50；BatteryMFormer保留原300epoch/patience30。其余模型特定学习率、dropout、正则和训练期auxiliary权重以原冻结配置为准，禁止新网格搜索。

显存不足可以用microbatch和梯度累积保持既定有效batch；记录实际成功更新、耗时、显存、参数量与早停/到限。不可把不同优化预算称为参数匹配机制实验。不会基于目标效果自动补种子、续训或增减模型。

8个source选模均结束并封存后，才统一计算新增模型的目标成绩。P0已有测试诊断不参与新超参、架构或选择；在新配置LOCK中明确这一点。所有实际与设计的接口差异如实记录。

## 6. 统一报告与可作出的决定

并列报告：原B0/B1/B3/B4、原两Ridge、新CPTransformer-VIQ和BatteryMFormer-VIQ。历史六baseline仅保留独立参考表，不混入同信息胜负计数。

必须回答：

1. 本轮大幅跨域水平偏差中，起点误差、未来增量误差及二者交叉项分别有多大？
2. 原EPO二阶通路在真实训练参数/输入下是否达到有意义的数值尺度？冻结移除它的影响多大？
3. 严格VIQ、相同四LODO下，已有成熟强基线是否仍优于/劣于普通Mamba-Flow？
4. 哪个具体误差在强基线之间共存，哪个只是弱模型或特定表示的局限？

科学解释：
- 源验证显示起点误差占重要部分时，可以研究纯信号下的起点估计与后续变化协同；不能直接恢复真实SOH输入或把oracle当模型成绩。
- 去掉起点误差仍存在显著增量误差时，才把主要建模注意力放到未来轨迹映射；现有证据不自动指向某个新Mamba层。
- 基线若解决了当前Mamba的主要错误，应先比较其有效信息流，而不是替弱Mamba寻找更复杂的补偿模块。
- 如果范围与误差仍未定位，不自动发明“EPO-v2”。交付证据和限定结论，不夸大唯一物理原因。

没有任何上述情形自动授权下一轮模型搜索。整个本任务仍须连续完成P0与8个基线，不以P0正负结果停在中间。

## 7. 文献定位：复用已有知识，不把经典性质当创新

本轮先查阅的原始文献：

- Ibraheem等：Early prediction of Lithium-ion cell degradation trajectories using signatures of voltage curves up to 4-minute sub-sampling rates. Applied Energy 352 (2023),121974. DOI:10.1016/j.apenergy.2023.121974。已研究最早100圈电压签名预测退化轨迹，说明签名表征本身不是新空白；任务/划分不同，不搬用其误差作同协议成绩。
- Cirone等：Theoretical Foundations of Deep Selective State-Space Models. NeurIPS 2024。原文页面：https://proceedings.nips.cc/paper_files/paper/2024/hash/e6231c5f46598cfd09ff1970524e0436-Abstract-Conference.html 。它给出选择性SSM的表达力理论；不保证当前EPO小样本LODO收益。
- Geslin等：Selecting the appropriate features in battery lifetime predictions. Joule (2023)。DOI与完整书目信息从原论文核实；其重点是输入特征、部署使用场景及比较对象对齐。不要把工况相关信息一律当作非法捷径。

## 8. 交付

新分支建议名：`codex/viq4lodo-baselines-attribution-v1`。

保存新LOCK、8条训练台账、同信息适配说明、P0三个分析表、新模型逐电池预测与可重算评分、最终研究结论。私有原始数据/大权重遵循仓库原策略，不上传个人密钥或token。

禁止把source-validation出现次数当独立电池；不把4个历史困难域称十域平均；不把数学合成测试通过称成模型贡献；不承诺CCF录用。

优势：任务和信息预算保持不变，用有限训练完成原本缺失的强对照，直接区分起点估计与未来变化问题。风险：仍单seed、四个已暴露困难来源；oracle诊断使用标签、不可部署；不同端到端基线不隔离单模块因果效应。所有风险必须随主结论报告。
