# 小样本表格基础模型：两项原文与官方实现评审

2026-10-21；只读文献任务。**TabPFN-v2 回归值得列入未来强直接基线的候选；ICML 2025 原版 TabICL 不宜直接列入连续容量回归基线。** 这不改变已冻结99次试验，也不是批准下载权重或追加矩阵。没有读取该试验中途结果、真实研究数据或新标签。

## 两篇论文实际做了什么

**TabPFN。** Hollmann 等，Nature 637:319–326（2025），正式归属已核。其预训练目标为
\(\mathbb E_{D\sim p(D)}[-\log q_\theta(y_{test}\mid X_{test},D_{train})]\)，在合成表格任务上近似指定先验下的后验预测。以单元/小特征组为 token，层内依次做特征间、样本间 attention 和 MLP；回归输出分段常数概率密度。下游把合法训练标签作为 context，不必做梯度更新。[正式论文](https://www.nature.com/articles/s41586-024-08328-6)，[同文全文镜像](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)。

**TabICL。** Qu 等，ICML 2025、PMLR 267:50817–50847，论文与原版代码均是**分类**。先对列做诱导集合 attention，生成 \(W,B\)，以 \(e=W\odot x+B\) 嵌入数值；再按行交互，以四个 CLS 汇成512维行表示，最后用带训练标签的 ICL Transformer 输出类别概率。正式方法中列模块3块/128诱导向量、行模块3层、ICL模块12层；合成预训练增加树式先验。标签只在最后ICL阶段加入。[正式论文及PDF](https://proceedings.mlr.press/v267/qu25d.html)。其大表分类速度不构成本任务回归收益证据。

## 官方核心代码：固定历史版本，避免 main 漂移

只读六个核心文件，共136132字节；不执行它们。TabPFN 固定官方 `v2.0.9_`，commit `9b8f498fef327548c51c17edb747f705fc7dcaac`（2025-05-07）；TabICL 固定 `v0.1.0`，commit `201fa348c4bea1fe70ad2d16d56f6a883a8bf167`（2025-05-05）。它们是论文年代的官方发布版本，**不冒称逐位复现论文实际权重及环境**。

| 实际核读文件 | 核心证据 |
|---|---|
| TabPFN [regressor.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/regressor.py) | `n_outputs_=1`；`fit(X,y)` 无 groups/sample_weight；fit-local目标标准化；默认8成员；预测可输出均值/中位数/分位数 |
| TabPFN [transformer.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/transformer.py) | `single_eval_pos` 切分 context/query；test 标签显式设为 NaN（535–565行），不接受真值反馈 |
| TabPFN [layer.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/layer.py) | 样本间 attention 以训练行为 K/V；test 行不相互读取（341–395行） |
| TabICL [classifier.py](https://github.com/soda-inria/tabicl/blob/201fa348c4bea1fe70ad2d16d56f6a883a8bf167/src/tabicl/sklearn/classifier.py) | `check_classification_targets`、LabelEncoder；CPU选择；官方 checkpoint 下载地址；没有连续回归接口 |
| TabICL [tabicl.py](https://github.com/soda-inria/tabicl/blob/201fa348c4bea1fe70ad2d16d56f6a883a8bf167/src/tabicl/model/tabicl.py) | 三阶段实际层配置；默认 `embed_with_test=False`，列统计只取训练侧 |
| TabICL [learning.py](https://github.com/soda-inria/tabicl/blob/201fa348c4bea1fe70ad2d16d56f6a883a8bf167/src/tabicl/model/learning.py) | 仅训练行加标签编码；`attn_mask=train_size`；输出10类头及层级分类，不是容量分布 |

当前 TabICL 官方 main 已包含后继版本与回归器；本次不精读第三篇论文，**不能把后继回归器归入ICML2025原版**。把容量离散化再分类，或另训回归头，会新增目标/超参数/训练合同，不是原任务下的即插即用控制。

## Kim 的信息边界：可以表示，分组必须由调用方保证

TabPFN 可把一块电池的每个 query 当作一行：输入仍用同一已冻结信息臂的133维特征，包含相同5容量历史、共同mask、h及该臂获准的计划前缀。预测标量残差，再按同一 Q4 锚定恢复Ah；不加DI、battery/order/fold身份、真实寿命或未来实测工况。它不要求未知未来控制，也不提供连续状态传播、顺序组合性或单调轨迹的保证。

必须保留以下边界，模型接口不会自动完成它们：

1. **先按完整操作组划侧，再构context。** 最终拟合侧48电池对应960个query行，但只有16操作组；内层24电池对应480行/8组。不能随机拆960行，更不能把heldout电池的其他query标签塞入context。来自其他合法拟合电池的完整20槽监督属于既有population训练预算，不是本电池在线未来观测。
2. 查询侧只给特征，无真容量、teacher forcing或测试时在线更新。所读attention实现阻断test→test信息，**整个Regressor预处理链对test batch是否无传导仍未知**：若归一化或ensemble处理使用全test行统计，未来query特征可能间接影响早期query。本次六文件范围未认证这条边界，不再扩读；未来实际使用前须不看误差地做人造输入变形验收，明确改变query之后的计划不能改变较早预测，不能仅凭attention mask宣布整个流水线已安全。
3. 原队列每例20槽全支持、每组3重复，组/电池等权目标对应常量row weight，所以**没有sample_weight在此特定平衡队列不是硬阻断**；但PFN内部ICL仍不等价于原MSE优化。原接口没有sample_weight/groups，缺失支持或不平衡时不能偷偷用行复制冒充相同目标。评分仍须逐电池、再24组等权，bootstrap不能改按960行。
4. 这是**同部署输入、不同外部预训练预算**的强基线资格比较，不是参数/算力匹配消融。`fit` 没有下游梯度更新，也仍消费训练标签、拟合预处理并建立context，不能记成“完全零学习”。均值/中位数、成员数与模型文件必须事前固定，不能在OOF上挑最好版本或预测统计量。

因此，TabPFN可检验更强的直接表格学习器是否复现当前HO；若它有效，也不能据此归因于物理状态、attention必要性或新方法。若无效，也不能排除所有history-only预测器。**使用foundation backbone本身不新颖**，更不能因它是Nature模型就替代电池问题与必要消融的论证。

## CPU、许可与来源的实际限制

- **CPU尚待有界实测。** 固定2025 [TabPFN README](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/README.md)建议CPU只用于约1000行以下，960训练行已接近边缘，另有480查询行和133列、默认8成员。接口可选CPU，不等于已验证本机内存/时延；论文GPU秒数不能外推。TabICL也能选CPU，但本任务没有原版回归资格，没必要为其分类速度做额外工程。
- **版本和许可不能混用。** 所核TabPFN代码的[许可](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/LICENSE)为Prior Labs 1.0（Apache2衍生、附额外署名条款）；官方v2-reg当前[模型卡](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/4972a65a1b30806315c6f92499959ffbfc69a673/README.md)标1.1，须分别登记。TabICL固定代码[BSD-3-Clause](https://github.com/soda-inria/tabicl/blob/201fa348c4bea1fe70ad2d16d56f6a883a8bf167/LICENSE)，官方分类权重元数据也标BSD-3-Clause。当前main的许可标识不能替代历史checkpoint的条款。
- 官方来源分别是 `Prior-Labs/TabPFN-v2-reg` 与 `jingang/TabICL-clf`。本次只读模型仓库元数据：revision分别为 `4972a65a1b30806315c6f92499959ffbfc69a673`、`eaf789a9b25ee8486d6f48997ba076f850bbc30b`；**权重下载0，未核checkpoint字节或兼容性**。未来应固定具体文件/revision/SHA、本地加载及禁自动下载，不采用hosted client传出私有context。官方论文声明合成预训练，也不能代替实际所选权重的来源核对。

## 阅读深度与决定

已读Nature正文/Methods的架构、合成先验、训练目标与推理/回归细节；TabICL正式PDF第1–6页及E.1，另核分类接口与上述六文件核心路径。Nature站点重定向与web PDF访问失败后，合法取得NLM同文HTML和PMLR链接的正式PDF；没有把摘要当全文。HTML解析缺少bs4时用标准库，未安装依赖或改变正在实验的环境。

**方法可行性置信度：TabPFN同信息回归接口为高，CPU实际成本与本任务收益未知；TabICL2025不直接支持连续容量为高。** 保留TabPFN作为未来强直接基线候选即可，原TabICL2025暂不加入；不扩成foundation模型竞赛，不形成新矩阵或新颖性主张。两者都不能替代当前99次已登记信息对照。

文献缓存仅含两篇论文、六个核心源码及README/许可/元数据；下载清单为 `.cache/autonomous_research_20261020/literature/small_tabular_primary_20261021/DOWNLOAD_MANIFEST.json` 与 `WEIGHT_METADATA_MANIFEST.json`。TabICL正式PDF SHA256 `0a8b2b370f55a93af346ab889dd699256def80ef967740cfa876277ff9ae8617`；Nature同文HTML `4d15a15e4db86a193a563e8b664de3c663b3e3998f90bbb0f5b64ede5c806fea`。研究数据读取、权重下载、官方代码执行、fit、forward、优化器更新、Git操作均为0。
