# 未知未来运行输入：有限方法原文审查

**决定：保留“前缀条件下的边际预测”这一合法任务，不以未来工况未知为由宣布不可预测；也不把需要未来计划/预报的条件预测当作同信息基线。本次找到直接相关的TimeXer，但它不能识别当前I/T收益的状态/代理来源，不能为V高级编码器重新立项。停止扩搜，不生成新fit矩阵。**

## 1. 只选一篇直接相关正式论文

Wang等，**TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables**，NeurIPS 2024 Main Conference，卷37。正式录用身份由[会议论文页](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0113ef4642264adc2e6924a3cbbdf532-Abstract-Conference.html)核实；本轮已读取正式30页PDF方法pp4–6、H.1 p19，并目视检查p4与Fig.11 p20，而非只读摘要。[正式全文](https://proceedings.neurips.cc/paper_files/paper/2024/file/0113ef4642264adc2e6924a3cbbdf532-Paper-Conference.pdf)

正文Eq.(1)为历史目标与历史外生序列映射到未来目标；目标分patch、外生序列分变量token，global token通过cross-attention桥接，线性头直接输出、平方损失。H.1另列加入**未来外生预测值**的示例，来源是日前预报；它不是“无未来外部信息”和“已知真实未来控制”同一设定。示例更好不能替未知未来工况合同背书。这里仅概述这些与信息边界相关事实，不援引论文“causal”措辞作为可识别性证明。[正式全文pp4–6、19–20](https://proceedings.neurips.cc/paper_files/paper/2024/file/0113ef4642264adc2e6924a3cbbdf532-Paper-Conference.pdf#page=4)

有限检索范围为2024–2026 ICLR/ICML/NeurIPS相关原文；找到该直接相关2024正式论文即停止。检索中出现的2026 under-review条目未当作已录A会证据；不声称已穷尽后续文献，也未重复FNN/DIF/DCL/TimeBridge/FunctionEncoder。

## 2. 官方实现实际使用了什么

官方仓库经会议页关联为[thuml/TimeXer](https://github.com/thuml/TimeXer)。本次4个小文件固定到commit **76011909357972bd55a27adba2e1be994d81b327**，只做静态读取，无import模型、forward或运行官方实验。

| 核验点 | 代码证据与边界 |
| --- | --- |
| 预测输入 | `forecast`与`forecast_multi`实际读取`x_enc/x_mark_enc`，完全不读取`x_dec/x_mark_dec`；AST参数Load核对相同。目标列及其余历史列分别编码，一次输出整个预测窗。故标准核对路径不要求未来真实I/T/V、隐状态全集或导数标签。[模型L157–225](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/models/TimeXer.py#L157-L225) |
| 切窗与标签 | Custom loader的输入为`[s_begin:s_end]`，目标覆盖历史label段和未来pred段；测试循环将未来decoder槽置零，而TimeXer也不使用decoder参数。未来目标随后用于评分，不存在该路径内逐步喂入未来真值以生成本预测窗的teacher forcing。[loader L291–304](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/data_provider/data_loader.py#L291-L304)、[测试L190–228](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/exp/exp_long_term_forecasting.py#L190-L228) |
| 不等于一次前缀长预测 | 切窗索引前移后可用新的真实历史，属于滚动起点数据；不能把跨多个窗口的评测当作单一电池cutoff后永不更新的完整寿命预测。[同一loader](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/data_provider/data_loader.py#L291-L304) |
| 实现限制 | 外生embedding仍是固定长度线性映射，没有由此自动获得任意稀疏RPT观测模型。核对的标准路径未提供单独future-exogenous入口；没有定位H.1(f)示例的完整复现管线，故不声称重现了其额外未来预报实验。[embedding L129–143](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/layers/Embed.py#L129-L143)、[模型](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/models/TimeXer.py) |

额外的执行边界：官方训练例程每epoch计算并打印test loss，early stopping使用validation loss；这不是本项目封存outer合同允许照搬的执行方式，也不能据此认定作者实际以test选模。[训练L159–174](https://github.com/thuml/TimeXer/blob/76011909357972bd55a27adba2e1be994d81b327/exp/exp_long_term_forecasting.py#L159-L174)

## 3. 当前任务应区分的三个量（本项目的概念推导）

令$\mathcal F_t$为cutoff前真正可得的容量/RAW/元数据，$U_+$为尚未发生的未来运行输入，$Y_h$为固定日历距离$h$的提供容量。

1. **未来运行未知的边际预测**：
   $$p(Y_h\mid\mathcal F_t)=\int p(Y_h\mid\mathcal F_t,U_+)\,p(U_+\mid\mathcal F_t)\,dU_+.$$
   可以直接学习这个条件分布或相应损失下的最优点预测，并不要求先重建全部未来工况。其适用性依赖历史样本下未来运行分布的可迁移程度。
2. **已知操作计划的条件预测**：$p(Y_h\mid\mathcal F_t,U_+=u_+)$是更大信息集下的不同任务。事后真实未来I/T不可以伪装成cutoff已知计划；该统计条件分布也不自动等于干预分布$p(Y_h\mid\mathcal F_t,do(U_+=u_+))$。
3. **cutoff前已发布的外部预报**：若另有带发布时间的未来天气/负荷/计划预报，可以作为当时可得信息；其误差、版本与信息预算必须保留。若$\hat U_+$只是原$\mathcal F_t$的确定函数，它不增加信息集合；两阶段网络可能改变归纳偏置，却不能把效果写成获得新观测。需要真实外部预报时，不能拿事后记录替代。

这一区分是对研究问题的约束，不是TimeXer提出的识别定理。未知未来输入使“给定特定未来计划的反事实轨迹”缺乏依据，并不使“当前人群/运行分布下的边际容量预测”在逻辑上无效。

## 4. 对本轮瓶颈的可迁移判断

**优势：**TimeXer标准预测路径给出明确反例：利用历史外生记录预测未来目标，不必把未来实际外生值作为模型输入。因此无需为了恢复全部未来工况而无限延后当前边际预测问题。

**限制/风险：**历史I/T可通过提示未来运行分布、类型或设计条件而改善远端平均预测；这与编码个体退化状态是不同解释。TimeXer的token/attention并没有区分它们；其密集内生历史也不能直接替换当前稀疏容量观测。把该模块拼到现有模型不会补上识别证据，且无自身V观测样本的V增益更不能由它正当化。这里属于本项目推论，不是援引论文证明电池结论。

- 对信息流判定：**高置信度**，有正式方法、固定源码及静态参数路径交叉核验。
- 对H.1额外预报分支的可复现性：**未完整验证**，不能据示例预期迁移收益。
- 对当前电池上的先进结构必要性：**无新增支持证据**；不推荐由此启动TimeXer、controlled dynamics或未来工况生成器矩阵。

当前最小问题仍是已登记的“IT远端增量究竟为个体状态还是可得运行/设计代理”；它可以在未知未来输入下成立，不应改题成oracle计划条件预测。本轮到原文边界核验为止，0新fit、0电池数据读取、0outer、0Git；不复活阴性V方向。

## 5. 访问与版本证据

访问日期2026-10-21。正式PDF实际获取10978793B、30页，SHA `c2ec27241da87e0559c4f797f5a23d20f725c215c1decb8f007afeb5bfd85964`。网页PDF解析因大小限制失败、OpenReview浏览验证未提供全文，均未冒充已读证据；最终是正式会议PDF下载与本地抽取/关键页目视核验成功，作者arXiv v3 HTML仅作交叉核对。没有下载数据集或权重。

| 固定官方源码 | SHA-256 |
| --- | --- |
| `models/TimeXer.py` | `b334d7869544d0a5de7a35501d0342d7bd0be4ebda06ccc045855a42819728c0` |
| `exp/exp_long_term_forecasting.py` | `c235090c91d22275ba871ed6972a9e4521c6b5b53239ef38b4a757b742adcacc` |
| `data_provider/data_loader.py` | `a9b10ba542aea4796ab8fa0742c91da2e97e924edaf813d8b7a520c7d9564cb4` |
| `layers/Embed.py` | `17e7c3577324c41a0da427a199c955b782fde905aabb1f7cbc3c4e15ebd4ae35` |

全文、4个官方小源码、URL/字节/hash清单及AST参数路径记录只存本地私有文献缓存；公开只保存本评议。这里是阅读审查，不是官方实验复现。
