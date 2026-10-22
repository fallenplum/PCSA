# 早期参考作为可迁移观测context：方法资格评审

2026-10-23。只读文献与既有报告；真实数组、标签、权重、模型调用、训练和Git写操作均0。**本轮只选1篇新增正式论文，不以已读NCF、DCL、Dreamer、DIF或前缀反馈方法充作新发现。结论是可以推进一个可证伪的信息迁移问题，暂不立新网络，也不救援HMRD或旧observer/HCLD的STOP。**

## 1. 当前结果究竟支持哪一个问题

已完成C-v1中，给定完整容量历史H与支持摘要M，增加早期数值参考R后，全程MAE由0.074373159降至0.064143010，相对改善13.7552%；4/4任务的两种子风险均值方向有利。近端[100,150) MAE由0.005563681升至0.005571259，相对恶化0.1362%。这些是同源域source-validation选模结果，不是未见域证据；任务名中的inner/outer不代表本轮评估了inner/outer。[冻结合同](../c_raw_information_v1/PROTOCOL.md)、[原结果报告](../c_raw_information_v1/RESULTS_REPORT.md)。

R可能描述测量协议、初始状态、量程/尺度或其混合。**“像域指纹”与“具有预测价值”不互斥**：真实观测条件会改变提供容量的含义及未来风险；应排除的是只记住已见组的偶然映射，不能先把所有条件信息对抗删除。合法目标仍是提供容量代理的条件预测，不以识别不可观测电化学因果状态作为立项前提。

## 2. 新增原始方法：ICRM，而不是另一种隐状态反演

Gupta等，*Context is Environment*，**ICLR 2024正式Conference**。已核[官方记录](https://proceedings.iclr.cc/paper_files/paper/2024/hash/03645743ea35690f30d795d6bac149a5-Abstract-Conference.html)、[42页正式PDF](https://proceedings.iclr.cc/paper_files/paper/2024/file/03645743ea35690f30d795d6bac149a5-Paper-Conference.pdf)及论文指定[官方仓库](https://github.com/facebookresearch/ICRM)。实际精读正文§2–5、实验设置相关段与附录A.3/A.4相关假设；未声称逐页阅读全部附录或复现作者实验。

核心训练为同环境episode上的条件风险：

\[
C_j^e=(x_1^e,\ldots,x_{j-1}^e),\qquad
\widehat y_j^e=h_\theta(x_j^e;C_j^e),\qquad
\min_\theta\;\mathbb E_e\sum_j\ell\big(h_\theta(x_j^e;C_j^e),y_j^e\big).
\]

训练用源环境标签，但context仅含输入；测试用同一环境此前未标注输入，不做梯度适应。论文证明依赖条件IID、可从context摊销环境信息等假设；完整OOD结果还限定生成分布、环境参数区域及无限context。**不能把其定理直接换成“五个电池记录足以恢复新域规律”。** [原文§4、定理1–3](https://proceedings.iclr.cc/paper_files/paper/2024/file/03645743ea35690f30d795d6bac149a5-Paper-Conference.pdf)。

第一性原理限制：若两环境具有相同可观察输入分布却有不同目标条件分布，未标注context不能普遍判定哪一个预测映射成立。这不否定预测；它说明跨域成功必须靠实际分组留出检验，不能由“context-aware”名称保证。

## 3. 恰好5个官方核心源码的已核边界

|核心文件与实际核读入口|可以确认的实现事实|
|---|---|
|[algorithms.py](https://github.com/facebookresearch/ICRM/blob/main/algorithms.py)，ERM.update、ICRM.predict、_evaluate_robust、evaluate|将同环境样本变成序列；源标签进入分类损失。评估在no_grad下生成/重复KV cache，没有在线优化。|
|[networks.py](https://github.com/facebookresearch/ICRM/blob/main/networks.py)，GPT2Transformer.__init__/forward|特征线性投影→从配置初始化的GPT2Model→线性分类头；实际嵌入只有xs。ys只用于索引/形状，不能因API接收y就断言真实标签值进入预测。未下载GPT预训练权重。|
|[dataset.py](https://github.com/facebookresearch/ICRM/blob/main/dataset.py)，FEMNIST.make_dataset、TinyImagenet、WILDSEnvironment|context来自同client或预分组环境的观测；部分基准按域元数据构造cache，并非任意混合样本。当前实现不等于单条退化轨迹辨识。|
|[main.py](https://github.com/facebookresearch/ICRM/blob/main/main.py)，train_loaders、validation_cache与holdout_test_cache、选模分支|逐环境loader训练，验证/测试分别使用其cache；源码包含标签评分/验证选模，不是整个评估流程绝不读取标签。|
|[utils.py](https://github.com/facebookresearch/ICRM/blob/main/utils.py)，InfiniteDataLoader|环境内随机有放回采样，再组成batch。这与电池早期固定5个相邻槽位的时序依赖不同。|

**信息预算：**不需未来actions、物理参数标签或测试时目标值反馈；训练需要源环境组织。部署可不提供显式环境编号作为模型特征，但需要同环境/缓慢变化的观测流或可靠分组。把未标注目标域其他电池加进context会扩大本任务信息预算，不能悄悄使用。单电池R也不是论文的多样本环境context。

初审版本边界：2026-10-23通过网页读取官方main上述5文件的指定核心路径；仓库网页显示已归档。初审时GitHub commit API/历史页及本机沙盒请求未取得固定身份，没有把网页快照称为固定版本复现。随后root用已授权只读网络请求成功将同5个官方文件固定到提交`f021278733e346a405e5c5ae7ebd8ecea2670e48`，核读predict与GPT2Transformer.forward的输入路径，并保存原字节SHA；见[LITERATURE_SOURCE_IDENTITY.json](LITERATURE_SOURCE_IDENTITY.json)。这补齐源码快照身份，仍不是运行复现；未安装或运行作者代码，未访问作者数据、权重或账户。

## 4. 与既有PCSA的实质差别与重复区域

|已有对象|本次不同之处；不能借用的旧结论|
|---|---|
|N5/N6、SAED3|旧路径是未来容量几何/因子解码或潜状态rollout。ICRM研究未标注环境观测如何改变条件风险，不识别容量因子或积分未来退化率；但这也不证明需要新的状态网络。|
|N43、N45|旧曲线信息探针与源未来残差检索没有单独证明R在留出源组的迁移性；跨电池context注意力若引入其他电池，还会与当前单电池部署预算冲突。|
|N46|N46从已观察前缀的预测误差估计未来修正；ICRM的context没有标签响应/GLS系数解，推理无适应优化。不能把R改叫“环境响应”后复活PRFA。|
|早期参考调制/冻结读出|这些已研究同电池参考进入token或输出读出；普通参考读出已有有限信号，条件cross-attention必要性未成立。再次增加reference attention不是新机制。真正未回答的是该条件增量是否超出已见组映射。|

旧方法边界复用[六文件审查](../LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)、[冻结参考读出决定](../../n36_frozen_reference_readout/INTERPRETATION_AND_LIMITS.md)；本轮没有重读旧核心源码或恢复checkpoint。

## 5. 唯一建议：迁移条件风险的证伪设计，不移植多电池attention

可判定假设为：**在没有目标域标签、其他电池context和显式域输入时，本电池R在给定H、M后仍能降低留出源组风险。** 决定量可写为

\[
\Delta_e=\operatorname{MAE}_e(f_{HM})-
\operatorname{MAE}_e(f_{HMR}),
\]

其中e的全部电池不参加该折拟合或选模，组信息只用于划分/报告，不送入部署模型。先保留现有简单直接函数、R定义、主指标及近端风险，而不是先加网络。容量、训练路径和表示差异仍须公开；这不是纯信息量测定。

未来独立立项应遵循三个最小边界，**本文不注册预算、任务清单或启动执行**：

1. 留出单位是预定源组，不能把同域留电池当作未见域。交叠任务不可拼成更多独立域；先明确唯一队列/组及既有开发暴露，不用outer补证据。
2. 所有新scaler、派生列筛选和选模只能看非留出组。原C scaler已使用原source组，不能原样复用后声称严格零目标域统计暴露；若不能在已认证前缀合同下重建统计，只能降格为既有加工数据上的回顾性迁移，不能改旧制品又称原C复现。无需重做全数据清洗或追求未知现场元数据。
3. 统一封存留出预测后比较总体、每组、近端与电池覆盖。若增量只在已见组出现，或未见组风险不稳定，就否决**当前R表示的可迁移资格**；不反推全部RAW无信息。若保持稳定，也仅支持可迁移的观测条件角色，仍不能区分协议代理与个体状态，更不能证明attention、元学习或物理隐态必要。

**优势：**直接针对当前证据缺口，保留合法可观察context，使用强匹配控制即可证伪，不需要额外未来操作或迟到标签。**劣势/风险：**源组少且历史已暴露、组标签粗、组间容量分布及测量协议同时变化；域外点收益不等于因果识别。条件IID与多样本support不匹配，使直接ICRM结构迁移依据不足。

**最终资格：问题可立，网络不立。** 方法接口与不直接移植判断置信度高；R是否真正可迁移的证据置信度低，当前尚未检验。论文只提供可证伪视角，不构成新网络创新、性能承诺或CCF B/A达标依据；旧32fit门槛和所有STOP完整保留。
