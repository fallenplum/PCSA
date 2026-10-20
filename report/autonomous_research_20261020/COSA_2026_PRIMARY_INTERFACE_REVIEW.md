# COSA 2026：标签到达、输出适配与旧 PCSA 的迁移边界

2026-10-21。问题资格阅读，不是复现或新候选验收。**正式 ICLR 2026 身份已核；COSA 的主要前提是预测后真实观测持续到达。该前提不能原样移入固定 K100、此后不再观察标签的长 open-loop 任务。** 在 K100 内重放历史预测并利用已观察误差，原则上合法；但那要求额外的“前缀误差可外推至远未来”假设，原论文没有替我们验证它。

## 1. 原始来源与实际读取范围

- [正式会议条目](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2a8ce71baac4c89bf9ff479d8240c7d9-Abstract-Conference.html)、[正式论文及附录](https://proceedings.iclr.cc/paper_files/paper/2026/file/2a8ce71baac4c89bf9ff479d8240c7d9-Paper-Conference.pdf)：Jeonghwan Im、Hyuk-Yoon Kwon；PDF 共30页并有正式会议页眉。实际提取全文，精读方法 pp.4–6、算法/参数量 p.13、局限 p.10、附录的上下文/门控/校准分析；阅读其余实验讨论，未逐格复算结果表。另渲染并目视核对 pp.5、13 的公式和算法。参考文献列表不作为额外论文阅读。
- [作者官方仓库](https://github.com/bigbases/COSA_ICLR2026)，固定 `527c0feb9e997dd85af485ee027616b446e4ae77`，提交时间 `2026-08-13T06:06:10Z`。**恰好5个核心源码**，未导入或执行；另读 README、提交和目录元数据。目录条目独立重建的 Git tree 为 `d628639753ab217c8864ec3556db2ec10dcc5770`，与 commit 指向一致；五文件 Git blob 均匹配该目录。
- 文献缓存位于 `.cache/autonomous_research_20261020/literature/cosa_2026_primary_20261021/`。新增数据/标签/权重访问、模型调用、fit、优化器更新和 Git 写操作均 **0**。

|资源|实际覆盖|SHA256|
|---|---|---|
|正式 PDF，4,437,467 B|主文与附录；下载不等于复现|`56617a3aa25156b7fae39a6919607fb86accf615eafab985db38ebf1a603051e`|
|[tta/cosa.py](https://github.com/bigbases/COSA_ICLR2026/blob/527c0feb9e997dd85af485ee027616b446e4ae77/tta/cosa.py)|适配器、冻结、缓冲、标签门、更新、评分路径|`aabba6fff6bffa2844aafd6427e5db9a55358277025eda16c4d39d448fdf47dd`|
|[models/forecast.py](https://github.com/bigbases/COSA_ICLR2026/blob/527c0feb9e997dd85af485ee027616b446e4ae77/models/forecast.py)|输入归一化、decoder未来数值置零、输出和GT分离|`a87945d4f6305dcca09a56b55559a8fa7abb0cb950278438e58aa3ef8c11f9c0`|
|[datasets/loader.py](https://github.com/bigbases/COSA_ICLR2026/blob/527c0feb9e997dd85af485ee027616b446e4ae77/datasets/loader.py)|test loader不shuffle、不drop last|`d5d4c3c2b0f25267c59f174f3f164785a20d6ae481901b87f07773eb310f2365`|
|[config.py](https://github.com/bigbases/COSA_ICLR2026/blob/527c0feb9e997dd85af485ee027616b446e4ae77/config.py)|默认超参数与partial/full开关|`6e647a8f24904b293f8359390d5e32dced8a37c2c3503d614c3fe39c0f137dd4`|
|[main.py](https://github.com/bigbases/COSA_ICLR2026/blob/527c0feb9e997dd85af485ee027616b446e4ae77/main.py)|加载已有最佳主干、分派TTA入口|`63a2d6257a67dc347b966fc66271926563787078c7b3f176aab18f5889bab4cd`|

未读第六个核心文件：dataset build、逐数据集 YAML、启动脚本、优化器工厂和各 forecasting backbone 未追加检查；因此不认证端到端 split/scaler、每个表格的真实配置、所有模型时间戳处理或实际实验身份。仓库源码标注继承 TAFAS 的许可，本次未核独立 LICENSE，不能据此认定可无限制复用。

## 2. 方程与部署信息预算

用 $p_t=f_\theta(X_t)\in\mathbb R^L$ 表示冻结主干输出，$c_t\in\mathbb R^K$ 表示已到达标签的近期聚合统计，方法为

\[
\widehat y_t=p_t+\tanh(g)\,[W(p_t\Vert c_t)+b],\qquad
\min_{W,b,g}\sum_{j\in\mathcal O_t}\|\widehat y_j-y_j\|^2+\lambda\|(W,b,g)\|^2.
\]

其中 $\mathcal O_t$ 必须只含决策时刻已观察的监督。单变量线性版本参数量为 $L(L+K)+L+1$；零 gate、零 bias、小增益 Xavier 权重使初始预测等于主干，之后只更新适配器。**gate 有界仅保证缩放系数有界，不独立保证线性残差、总修正或长期在线风险有界。** 论文 CALR 是余弦步长配合损失趋势、裁剪、正则和早停的工程调度；未提供其改善电池长预测或收敛至正确退化状态的证明。

信息时序必须区分：

|方式|预测后新增真实观测？|更新与预测的关系|
|---|---|---|
|论文的主协议|有；迟到后收集完整预测窗真值|先发预测，再以已揭示窗更新，用于后续预测；context也来自已揭示标签|
|当前代码 full 路径|有；`_drain_observed_batches` 按 `cur_step >= end` 放行|旧窗完整到达后，其GT均值进入buffer，并对缓存预测/当时context更新头|
|当前代码 partial 路径|有；批末已有早期样本部分目标|用三角mask的已观测前缀更新，再生成/拼接该批输出；不是原起点一次性固定整窗预测|
|本项目固定K100|100之后没有新标签输入|不能执行上述持续监督更新；只能停止适配，或把支持监督严格限制在≤100|

代码 `forecast` 虽返回完整 GT 张量供模拟器缓存/评分，送入基础模型的未来 decoder **数值**被置零；这本身不是未来容量偷喂的证据。future stamp仍传给模型，其逐字段定义未在五文件范围核定。context代码使用已完整放行批的 `cached_gt.mean()`，不是未观察预测值或部署可见的未来真值。多变量默认每变量一个线性头，但该 mean 会跨样本/时距/变量聚合；不能默认等同于每变量独立的近期状态估计。

## 3. 论文与当前代码不能混称同一次严格复现

1. **完整与部分标签不同。** 论文 p.10 将 partial masked updates列为后续工作；当前 `config.py` 默认 `POGT/PARTIAL_ADAPT/ADJUST_PRED=True`。批量第 j 个样本的已观察数为 `min(max(B−1−j,0),L)`。`_run_adapt_steps` 返回末次参数更新**之前**的一次全窗输出，`adapt_simple` 将其赋为 `pred`；随后仅部分样本的未观察后缀被最新头替换。对于多步更新，这个返回值已受更早步中的已揭示前缀监督影响。**不能假定所有已观察位置都保留了最初发行预测；全窗评分也不自动等于纯未知后缀风险。** 这足以阻止将当前默认管线直接称为本项目一次性预测对照，但不足以认定论文原结果发生泄漏。尚未核其论文执行 YAML 或发行版本。
2. **配置不同。** 论文默认 K=10、S=3、固定批 B=48；当前配置 K=5、S=20、B=25，fast模式将有效步数截到最多5，且默认变量独立门控。启动覆盖项未读，不能声称论文实跑使用这些默认值。
3. **CALR规则不同。** 论文算法在损失增加时减半、平台时乘1.1；当前 `_adaptive_learning_rate` 对微小方差的正趋势可乘1.2，显著下降可乘1.05，近平台乘0.8，再余弦调整。当前reset仅重设LR而未清空短loss deque。只报告可核差别，不推断哪一版产生了论文表格。

## 4. 与 N46/B1/冻结参考读出的实质关系

旧方法复用[既有六文件实现审查](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)和[冻结参考读出解释](../n36_frozen_reference_readout/INTERPRETATION_AND_LIMITS.md)，本轮没有重开其模型或样本。

|对象|已观察监督如何进入|与COSA相同/不同之处|
|---|---|---|
|N46 PRFA/GLS|K50/75预测后，使用全K100内的SOH支持误差；学得basis上解析求系数，外推K100后残差|已经覆盖“前缀预测误差→未来修正”；不是等待100后真值。COSA的梯度更新稠密输出头和统计context不同，但不自动证实更好的外推|
|N46 B1辅助控制|source训练加前缀支持loss，推理无适配头|不是部署反馈；旧P_FULL相对B1仅+0.001952pp未达门，不能把主要辅助收益重新归给新adapter|
|冻结A的参考读出R1/R2/R3|头在source未来监督下训练；推理只读K100状态、SOH、已知h及可选早期RAW参考|已覆盖冻结主干+独立输出残差；R3/R2仅有限且不一致优势。COSA的新区别主要是测试流中真实标签驱动的持续头更新，不是“冻结且不改token”本身|

**前缀内重放是允许的，不是COSA主实验的既有结论。** 可以先在较早历史截点作预测，等其目标全部落入已观察K100后再优化头；这没有读取100后标签。然而，后续仍只有一个有限前缀、重叠支持误差及更远的未知未来，必须重新证明其迁移有效性。N46已经给出支持拟合与未来收益脱节的反例；改成梯度头、gate或CALR不能消除该反例，也不能把原STOP改成PASS。若只在source离线训练头而部署不更新，TTA问题已被改写，接近既有输出读出/修正控制。

## 5. 本轮决定、优势与风险

**不因COSA启动新adapter矩阵，不重开N46、旧B1或reference-readout STOP。** 这是一项信息合同不匹配和独立证据不足的决定，不是对TTA、前缀适配或未来预测研究的全面否定。

可保留的优势：主干冻结、初始等价预测、直接在输出空间监督更新、明确迟到标签门，便于在真正有连续标签反馈的任务审计。风险：持续反馈不属于原K100合同；短期校准不保证远未来迁移；输出矩阵随L平方增长；批末修正与预测发行时点必须分开；当前HEAD不能替代论文运行身份。若将来另立“收到后续RPT后更新预测”的任务，标签可用时钟和更新后剩余预测区间将成为实质新合同；那也不是此轮已成立的新网络创新。

**置信度：高**——正式身份、固定五文件、公式/参数更新路径及与固定K100任务的信息差异；**中**——COSA式前缀内重放可能性的逻辑迁移；**未认证**——论文表格的严格代码复现、所有dataset时间/归一化链、电池上的效果、新颖性和真实部署有效性。本轮到此停止，未生成训练清单。
