# PCSA：FSD 条件证据监督 V1 — 可执行接续任务

日期：2026-11-06。仓库：`fallenplum/PCSA`。
基点：`60c11f09ca1c6746a01a9d772e43ef510b4e5fdc`。
建议新分支：`codex/fsd-conditional-evidence-v1`。

## 0. 执行范围与预算

本文件是有明确训练授权的任务，不是零训练阶段评审。新增 **FSD-EVID 一个配置 × 四个原 LODO 任务 × seeds 3407/2024 = 8 次训练**，每次最多 4000 次成功 AdamW 更新，总上限 32000。

复用上一轮 PM16、PA16-QUERY、FSD-CAP、FSD-ISO、FSD-SUB 五臂各8单元，共40个 selected；最终最多48个评价单元。四个正式教师及原训练 code/C 原样复用，**新增教师拟合0，新增EM迭代0**。不重跑旧学生，不补seed42，不启动META-MIX，不更改teacher rank/noise、蒸馏权重、网络或目标域名单。

有限合成验收、source-only教师产物身份检查后连续执行8个训练，封存全部source选择后再统一评价target并完成报告。不因第一折或第一种子的得分取消其他单元。例外仅为真实输入不可用、科学身份不等价或数值错误；不得把故障改写为模型负结果或暗中修改科学设置。

## 1. 上轮结论不改写

固定工件中的目标域宏MAPE：PM16 9.160728%；FSD-CAP 9.271091%；FSD-ISO 9.578642%；FSD-SUB 9.550641%。SUB未超过同容量CAP或PM16，SUB对ISO改善0.028001个百分点的95%条件区间跨0，两种子方向反转。

教师非零且C实际各向异性；学生能比零代码更好地预测教师posterior mean，桥接路径非零，但没有获得目标泛化增量。不能声称teacher完全没信息、分支没有工作或“未来无法预测”。这些对照也不证明不受监督的CAP没有未来信息：它的代码可自由重参数化。

本轮是新的目标函数检验，不是修复一个实现错误。旧SUB实现忠实于旧方案，不更改或撤销其结果。

## 2. 精确定义本轮问题

教师的零均值先验后验均值不是无收缩的真实状态。旧目标直接拟合这个后验值；本轮检验：保留相同矩阵曲率，但把训练信号改为已观测未来对学生条件均值提供的证据，是否更有预测价值？

这不是已经证明的失败根因。若所有样本C相同且可逆，下游网络可吸收固定线性坐标变化；真正需要检查的是随未来观测支持变化的样本依赖收缩。本轮也不能解决非随机缺失、教师模型错配或未知未来工况。

## 3. 原教师与新条件工作模型

使用原固定参数 m∈R^128、B∈R^(128×8)、σ²>0、eligible列掩码。对电池i的合法query行O：

- G=B_O^T B_O/σ²；Σ=(I+G)^(-1)；C=I−Σ。
- μ=Σ B_O^T(Y_O−m_O)/σ²，即原归档teacher code。
- 所有μ、C、m、B、σ²停止梯度，保持原teacher规范、source-train身份与隐坐标旋转。

令学生8维代码u=code_head(summary(X_1:K))作为一个**新的条件工作先验的均值**：

z | X ~ N(u,I)，Y_O | z ~ N(m_O+B_Oz,σ²I)。

边际分布为N(m_O+B_Ou,R)，R=B_OB_O^T+σ²I。这个单位条件协方差是固定工作协方差，不声称从数据中估计、被校准或等于真实电池残余方差；它与原边际prior的角色不同。

由Woodbury恒等式：B_O^T R^(-1) B_O=C，B_O^T R^(-1)(Y_O−m_O)=μ。

因此忽略不依赖学生的常数，并使用与旧SUB相同的二次项标度后：

    ell_EVID(u) = (u^T C u − 2 u^T μ) / 8。

原目标为：

    ell_SUB(u) = (u−μ)^T C (u−μ) / 8。

两者对u的Hessian完全相同，都是2C/8；梯度分别为2(Cu−μ)/8与2C(u−μ)/8。差别不是新参数、不同曲率权重或调大的gamma，而是线性监督项。

重要：这只是**代码坐标中的**曲率相同，不代表全网络Hessian、梯度范数或优化轨迹相同。

## 4. 网络图与训练信息边界

完全复用上一轮 `FutureSubspaceFlow`：PM16→128维summary→128→32→8代码头；8→128无bias融合；原r16 Flow与学习anchor不变。总参数105941、新桥接参数5416。

新arm只改loss。可以调用原构造器的FSD-SUB身份建立相同初值，再单独登记新损失arm；不得随机重建公共张量、加载selected微调、额外设置dropout或改变forward调用顺序。逐seed核验全部未训练张量与上一轮FSD-SUB初始化归档一致。

部署forward只接受raw VIQ、point_mask、cutoff与请求query。真实SOH、teacher μ/C、future mask、future长度、来源标签、材料/温度/协议均不得进入forward。训练期间也只能把teacher统计传给loss，禁止teacher forcing。推理输出来自学生u的原Flow读出，不用B u+m替换主预测。

保持前100条provided records、K40/60/80辅助、四个LODO目标HUST/RWTH/ISU_ILCC/MATR、其余九来源source池、train-only scaler、V1.1合法支持、原128个101–5000整数query与dense插值。保留原phase mask受静态容量阈值加工影响的限制；不得把provided record坐标称为已认证物理循环。

## 5. 目标函数与实现

保持原BOTH基准：

    L_base = L_F100 + L_A100 + 0.25*(L_FK + L_AK)。
    L_new  = L_base + 0.01*(mean_batch ell_EVID(u100) + 0.25*mean_batch ell_EVID(uK))。

gamma=0.01，aux=0.25；主辅标签与teacher code不移动；每个短前缀独立隐藏其后的输入。蒸馏/证据项分母仍为整个真实effective batch大小，包括无teacher观测行。microbatch累积不能按各microbatch单独平均。主未来/anchor仍保留旧合法点/anchor分母，不换来源权重。

**ell_EVID可为负，原因是删除了label-only常数。禁止clamp到0、abs或加可学习offset。** 这不构成数值故障。checkpoint仍只按原source K100 native点MAPE选择，不使用总loss或teacher损失选模。日志中不要把新的带常数约定loss直接与旧SUB总loss比较为“更好”；分列原预测项、证据项、梯度与实际预测风险。

为报告可另外计算label-only常数κ=(Y_O−m_O)^T R^(-1)(Y_O−m_O)，这样(8 ell_EVID+κ)是非负Mahalanobis二次项。κ仅在source产物检查时计算并冻结，不用于调参，不需要纳入训练标量。logdet R也与当前学生参数无关。

不求C逆、不构造C伪逆去放大teacher code、不删除小特征值、不额外加先验惩罚、不增大噪声下界。直接计算二次和线性项。原C对称化规则沿用；明显非PSD/不在range的产物必须作为身份/数值问题处理，不按目标误差修补。

## 6. 可以证明的内容与边界

### 6.1 后验更新等价关系（只作诊断）

若prior mean是u，则posterior mean为Σu+μ。证据梯度为2[u−(Σu+μ)]/8。这解释了“让新增未来证据不再系统性地修正学生prior mean”的学习方向。

实际实现用显式二次目标，不用stop-gradient后验目标平方损失代替，后者的高阶导数不同。

### 6.2 一维反例

B=1，σ²=1，Y−m的条件均值为1，则μ的条件均值=.5，C=.5。旧SUB的条件最优代码为.5；新工作似然的条件最优代码为1。它展示两种目标不同，**不证明真实学生输出无偏，也不证明旧模型最终轨迹必然有偏**。

### 6.3 条件一致性仅在假设下

若E[Y_O−m_O | X,O]=B_O z*(X)，且冻结模型/噪声均值正确，则E[μ|X,O]=C z*(X)。新梯度条件期望为2C(u−z*)/8；若E[C|X]在相关子空间正定，可识别该条件均值。若缺失机制依赖于X之外的潜在未来，或字典有错配，前提可能不成立。该结论不涉及真实LLI/LAM或未知来源泛化。

### 6.4 先验收缩与未知域性能不是同一件事

更不收缩的代码可能方差更高，尤其在弱支持方向；它可能更不适合未来预测。因此必须以主预测指标和同容量控制判断，不能以公式或代码重建分数直接晋级。

## 7. 有限前置工作，不单独停在分析阶段

1. 读取四个正式teacher归档、八个原FSD-SUB未训练初始化身份及40个复用selected身份。仅检查本任务使用的文件，不做全库环境复验。
2. 在source-train现有μ/C上记录线性项变化 d=(I−C)μ 的范数、相对μ范数、C的谱、teacher支持数与合法状态，分折和source域报告。不得读取target生成这些统计。
3. 小规模样本独立验证边际Gaussian二次式与自然参数式的值差仅为κ、梯度一致。
4. 运行随包14项CPU纯合成测试与GPU/microbatch、hidden-prefix和梯度路径集成检查。没有真实数据debug更新；合成数据也不做优化更新。
5. 正常验收后连续训练8个单元。作用量小只报告，不调gamma或teacher。若证明全部source样本d在锁定数值容差下为0而新旧梯度实际等价，登记NOT_DISTINCT_OBJECTIVE，禁止制造差异或报告为负结果。

## 8. 训练合同

AdamW，lr=3e−4，weight_decay=.01，betas=(.9,.999)，eps=1e−8；FP32，gradient_clip=1；effective_batch32，microbatch8；max成功更新4000；每100成功更新验证；沿用reset_at1500及之后10次不改善早停；不加scheduler。

Linux/RTX A6000/Torch2.9.1+cu128环境类；保留完整环境字段与已知历史边界。每卡至多一个本任务训练worker。不更改数据顺序、主辅随机前向顺序、预处理或source验证函数。

初始化从认证未训练模型开始，不从旧FSD-SUB/CAP selected继续训练。所有source选模封存、source重放封存后才统一评价target。保留按事先FP32容差的重放，不要求伪造bitwise同一；不得为容差通过反复挑选重放结果。

## 9. 研究比较与统计

唯一主比较：R(FSD-SUB)−R(FSD-EVID)的全程四域宏MAPE。

必要探索性比较：EVID对CAP、PM16、ISO与A-Q，以及native MAE/RMSE。使用同一组域内配对电池bootstrap10000次，seed20261106；先平均同电池两个seed的风险，再域内和四域等权。主区间95%，其他标为探索性，无整个研发历史的家族覆盖声明。

独立列出两个seed、四个域、全部337块主队列、288块近远端共同支持、电池等权、全部六窗口及四次完整删域敏感性。新分支、新seed汇总或新冻结均不消除历史target曝光。source191次context仅56个提供ID，不按191独立电池推断。

不把EVID代码对旧posterior mean的更大误差自动解释成更差：新目标语义已改变。使用共同的source heldout-observation似然、B u+m在合法query的重建风险（诊断非部署预测）、可观测方向梯度残差，以及真实Flow预测风险比较。source的code全零、训练code常数均值控制可由现有缓存计算，不增加模型训练。

记录融合范数、证据项与base梯度作用量、关闭融合的source-only冻结干预。代码更符合工作似然不等于Flow更好；冻结干预也不能替代重新训练CAP。

## 10. 结果解释与结束条件

- EVID优于SUB但不优于CAP/PM16：只支持教师目标的相对改善，不能升级模型。
- 代码/证据指标改善而真实预测未改善：不把辅助成功写成任务成功。
- EVID在两seed、多个来源与合理时距上超过SUB、CAP、PM16：才讨论进一步方法价值；仍不宣称校准、物理辨识或Mamba专有性。
- 无收益/作用量不足：保留原PM16与全部旧FSD结果，结束这一固定teacher家族，不自动调rank/noise/gamma、加seed、改缺失支持或增加更大teacher。

本轮不是新的论文级数学理论。条件高斯边际似然、自然参数和PPCA都有经典先例；价值在于检验当前早期VIQ任务是否需要区别“复制受先验收缩的后验值”与“用部分未来观测训练条件预测状态”。8个fit与完整报告交付即结题。

## 11. 必需交付

- EXPERIMENT_LOCK.json：模型、未训练初值、老师/缓存、输入、训练与统计身份。
- TEACHER_EVIDENCE_AUDIT.csv：source-only d=(I−C)μ与自然式身份。
- FIT_LEDGER.json、PRIMARY_RESULTS.csv、PER_DOMAIN.csv、PER_SEED.csv、NEAR_FAR_SAME_CELL.csv。
- SOURCE_EVIDENCE_AND_FUSION_DIAGNOSTICS.csv：避免用旧posterior MSE给新code下结论。
- FINAL_RESEARCH_ANSWER.md、FINAL_EVIDENCE_REVIEW.md：明确未证明根因、假设范围与独立novelty边界。
- 新loss与参考合成测试、完整运行日志与私有工件索引。原始数据、teacher/code/C、checkpoint、逐电池预测保持私有；只推送可共享代码、配置与脱敏聚合。

## 12. 文献依据

1. Tipping & Bishop, Probabilistic Principal Component Analysis, JRSS B 61(3), 611–622 (1999)，尤其3.1与3.4：后验公式、向零先验收缩和重建关系。
   https://www.microsoft.com/en-us/research/publication/probabilistic-principal-component-analysis/
   https://www.cs.columbia.edu/~blei/seminar/2020-representation/readings/TippingBishop1999.pdf
2. Karlsson et al., Using time-series privileged information for provably efficient learning of prediction models, AISTATS 2022：收益定理依赖高斯线性等条件，不把其保证迁移为电池结论。
   https://proceedings.mlr.press/v151/k-a-karlsson22a.html
3. Menon et al., A statistical perspective on distillation, ICML 2021：教师偏差与方差；原文讨论分类，不能直接引用为本回归机制的定理。
   https://proceedings.mlr.press/v139/menon21a.html

## 13. 本地参考代码状态

随包代码是loss/代数参考，不是已经完成PCSA集成的训练系统。14项CPU合成测试已运行通过，使用随机小矩阵且无任何优化更新。没有访问PCSA私有数据，没有产生真实实验结果。Codex负责按上面的身份和接口完成有限GPU验收及8个正式训练。
