# 文献与协议独立复核

日期：2026-10-30。任务依据：`CODEX_TASK_PCSA_VIQ4LODO_BASELINES_AND_ATTRIBUTION_V1.md`；复核基线版本：`27d8ad057d5b92a10103f96ea3d6f48a2609e4ee`。本文件记录训练前的文本、原实现和文献核验，不是训练完成证明，也不引入新的候选模型。

## 三篇原始文献的适用范围

| 原始文献 | 已核对的内容 | 对本轮的约束 |
|---|---|---|
| Rasheed Ibraheem, Yue Wu, Terry Lyons, Gonçalo dos Reis. *Early prediction of Lithium-ion cell degradation trajectories using signatures of voltage curves up to 4-minute sub-sampling rates*. Applied Energy **352** (2023), 121974. DOI **10.1016/j.apenergy.2023.121974** | 利用最早100圈恒流放电电压签名特征预测容量/内阻轨迹；特征筛选结合相关性、冗余和互补性，回归关键点后构造完整曲线。 | 电池轨迹预测中的签名表征已有明确先例。其电池体系、恒流条件、寿命筛选、划分及输出构造均与本轮不同，不能搬用其误差作为本轮基线，也不能把同一折线的重参数性质当成任意稀疏采样不损失信息的保证。 |
| Nicola Muca Cirone, Antonio Orvieto, Benjamin Walker, Cristopher Salvi, Terry Lyons. *Theoretical Foundations of Deep Selective State-Space Models*. NeurIPS **37** (2024). | 将输入控制的线性状态递推联系到线性 CDE，分析门控、对角/稠密转移的表达类，以及堆叠对表达力的作用。定理涉及紧致输入集合、门控条件及宽度极限等假设。 | 理论支持提出可检验的表达力问题，不保证有限维、小样本电池 LODO 中的优化或泛化收益；不推出当前 EPO 的二阶通路必然有效，不把数学合成验收作为模型贡献证据。 |
| Alexis Geslin, Bruis van Vlijmen, Xiao Cui, Arjun Bhargava, Patrick A. Asinger, Richard D. Braatz, William C. Chueh. *Selecting the appropriate features in battery lifetime predictions*. Joule **7**(9) (2023), **1956–1965**. DOI **10.1016/j.joule.2023.07.021** | 按部署用途区分电池个体差异与工况差异；输入中可编码工况的信息在不同任务中的价值和泄漏风险不同；比较对象应对应同一用途。 | 工况相关性本身不等于非法捷径。当前协议明确不提供元数据，但不能据此宣称已辨识纯内禀退化状态；跨来源误差需要信息预算与任务边界一起解释。 |

原始来源：

- Ibraheem 的[出版 DOI 页面](https://doi.org/10.1016/j.apenergy.2023.121974)和[作者所在大学正式记录](https://strathprints.strath.ac.uk/86945/)。
- Cirone 的[NeurIPS 正式论文页面](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e6231c5f46598cfd09ff1970524e0436-Abstract-Conference.html)、[作者论文 HTML，v4](https://arxiv.org/html/2402.19047v4)和论文指向的[官方实验代码](https://github.com/Benjamin-Walker/selective-ssms-and-linear-cdes)。v4 日期为2025-01-06，会议归属仍按 NeurIPS 2024，不混淆版本日期与发表会议。
- Geslin 的[出版社页面](https://www.sciencedirect.com/science/article/pii/S2542435123003197)和[作者公开预印本及“Now Published”对应关系](https://www.cambridge.org/engage/chemrxiv/article-details/641e0e9662fecd2a83623218)。预印本原题是 *Battery lifetime predictions: information leakage from unblinded training*，不能误写为另一篇独立发表成果。

检索限制：已尝试直接 Google Search URL，当前工具返回不可访问；通用网络检索可获取上述出版社、会议和作者机构的原始内容。出版社 DOI 的进一步直开存在403/跳转限制，因此没有声称成功下载或执行任何作者完整工程，也未把第三方聚合网页作为结论依据。

## 原基线实际代码核验

核验对象为仓库固定版本，不是根据模型名称推测：

- `configs/baselines.json`。
- `scripts/run_paper_cell.py::baseline_command`。
- `baselines/BatteryMFormer/run_main.py`。
- `baselines/BatteryMFormer/models/CPTransformer.py`。
- `baselines/BatteryMFormer/models/BatteryMFormer.py`。
- `baselines/BatteryMFormer/data_provider/corpus_dataset.py`。

| 项目 | 原实现的实际行为 | 本轮必须固定/披露 |
|---|---|---|
| CPTransformer 曲线主干 | `seq_len=1`、`early_cycle_threshold=100`，每记录 VIQ 展平，经 MLP 后进入历史 Transformer，100个128维输出整体进入5000维线性头。 | 保留这一主干与5000维输出头；不可替换成 Flow 后仍称相同基线。SOH 专属分支与部署输入没有关系，删除或禁用方式需记录。 |
| 原输出坐标 | corpus `soh_trajectory` 为完整5000个提供记录坐标；不是从101开始的新5000步。 | 预测 n 对应 `output[:,n-1]`，n=100 对应索引99，固定128个未来 Query 使用相同坐标，不由有效寿命决定。 |
| BatteryMFormer 部署预测 | VIQ/第四通道、历史特征与固定查询经 decoder、稀疏可学习 memory 和原输出头计算预测。 | 不读真实 SOH/CE/EE/metadata。不可用真实 SOH 产生“常量占位”；第四通道若置零或由合法 VIQ 确定，须预先固定。未提供真实 SOC。 |
| BatteryMFormer 原辅助 | 主 MSE + `100*recovery_loss + 10*embedding_alignment_loss`；训练期完整轨迹编码器产生 memory 对齐目标。 | 只允许 source-train 合法监督目标，未来标签不进入部署 encoder，不得将验证或目标标签写入 memory。目标编码器对被屏蔽位置的填充值及合法 mask 必须明确。 |
| life predictor | 训练前向会计算 life MSE，但原 BatteryMFormer 分支的总 loss 没有加入该项；冻结配置 `lambda_life_loss=0`。 | 不应添加寿命训练，也不能把 life_labels 作为预测输入。可移除这一无目标贡献的计算/分支，但须披露。 |
| 优化器 | 原 runner 使用 AdamW，只显式设置模型特定 lr 与 weight decay，其余为 PyTorch 默认。 | CP lr=5e-5、wd=.01、batch512；BMF lr=1.5e-4、wd=0、batch128。最终运行实际值写入 LOCK。 |
| dropout | CP=.2；BMF 的 JSON 没有 dropout 键，实际继承 parser 默认 `.1`。 | 不能把 BMF 缺失键解释为0或套用 CP=.2。 |
| 训练上限 | CP250/patience50；BMF300/patience30。 | 保留模型特定预算，记录到限与早停，不宣称参数/预算匹配的机制消融。 |
| 混合精度 | 原调用显式 `--use_amp`，Accelerator 选择 FP16；默认原累积步数1。 | 实际新 microbatch、累积、autocast、GradScaler 与成功/跳过更新次数应记录；不得把运行精度差异隐藏。 |
| 学习率调度 | 两模型均无 `lradj` 覆盖，原 runner 选择 constant，scheduler=None。 | 不沿用其他实验的 cosine 或 warmup。命令中的 warmup_epochs5 在 constant 下不起作用。 |
| 梯度裁剪 | 原命令虽然传 `--use_grad_clip --grad_clip1`，但固定 `run_main.py` 仅声明参数，没有实际 `clip_grad_norm_`/Accelerator clip 调用。 | “继承原 clip1”是错误描述。若保持实际原训练规则，应不执行裁剪；任何新增数值修复须训练前写明。 |

原 corpus adapter 会读取 SOH/周期特征，且会枚举1..100前缀，因此本轮不能直接调用它宣称严格 VIQ K100。应仅复用本轮已冻结的 record-local RAW、point_valid 与 fold scaler，在新的取数白名单中阻断不可用输入。旧源码、旧权重和旧曲线缓存都不是本轮可直接复用的部署模型。

## 任务文本中两处必要澄清

### 公共起点监督的尺度

任务5.1显式规定新增公共起点项为“权重1、native尺度”；主未来项规定沿用本轮固定 Query MSE。旧 EPO 实际是 encoded 未来 MSE 加 encoded anchor MSE。按任务字面，新基线应采用：

`loss_main = mean_masked((q_hat_encoded-q_encoded)^2)`；

`loss_public_anchor = mean_masked((0.8+0.2*a_hat_encoded-(0.8+0.2*a_encoded))^2)`。

后者等于 encoded anchor MSE 的0.04倍。若保持 BMF 原辅助，它们仍沿原 encoded recovery 与无量纲 alignment 定义、权重100与10。此处存在明确的端到端训练目标尺度差，必须随比较报告；不能称两代模型的完整训练目标逐项完全相同。也不能自行把 future MSE 一并改为 native 尺度，这会未经授权改变主监督与 BMF 原辅助的相对权重。无论采用何种实现，必须先冻结而非读目标结果后决定。

### 完整输出头与统一128 Query评价

任务要求保留原5000输出头，同时主监督只覆盖128个固定 Query 和 n=100 起点。其余4871个输出行没有直接主监督。文本没有要求用这些行直接计算主评分；固定 Query 与统一评价的合同支持预先登记如下接口：完整头正常计算并保存 `raw_dense`，主预测从头中抽取 `queries-1`，沿旧 EPO 的固定128 Query插值规则构建评分用 dense。n=100辅助仍取原头索引99。源验证选模与目标统一评分使用同一接口，不按结果在原 dense 和插值结果之间选择。

这是预测输出使用方式的明示适配，不是原论文全部原生输出协议的复现。若报告原 dense，只能单列其监督覆盖限制，不能以未训练行的误差归因于 Transformer 或 memory 机制。

## 验收与解释边界

1. 在真实训练前冻结实际配置、模型结构/初值、原输入/scaler/split身份、Query坐标、目标尺度、auxiliary、microbatch和评价接口；合成检查不能代替真实8fit完成证明。
2. P0 oracle 使用合法标签，仅为 `LABEL_USING_DIAGNOSTIC_NOT_DEPLOYABLE`，原预测与oracle在同一合法 anchor 子集比较；MSE交叉项保留符号，不当作可部署上界。
3. B3冻结移除面积项，保持面积输入 token；这是已学模型使用情况诊断。重新训练的 B4 是另一种学习算法对照，二者不可互相替代。
4. 新8fit全部源选模后封存，再统一评目标。P0历史暴露目标诊断不改变新配置、阈值、loss、模型或停训规则。
5. source-validation 191次出现只有56个不同提供ID；四个 context 存在重复，不把它们当独立电池。目标为四个历史暴露困难来源，不是十域平均或新盲测。
6. 本轮优势是补齐同部署信息下的成熟强对照，并把起点误差与后续变化分开。风险是单种子、重复开发域、不同端到端目标/参数/预算，以及上游 mask 已继承静态额定容量规则。不能由胜负直接确认单模块因果、物理退化状态或论文创新性。

置信度：以上关于固定源码的坐标、默认超参数、辅助损失和未实际裁剪的判断为**高**；文献的发表身份与作用范围为**高**；新模型的跨域表现、二阶通路使用程度与共同误差来源必须等待本轮工件，当前不作预判。

本轮没有授权下一轮架构搜索，原 EPO 不晋级结论继续保留。

## 新接续实现的独立静态审查（冻结前）

已逐文件阅读新 `common.py`、`data.py`、`train.py`、`driver.py`、`publication.py`、`adapters.py`。当前结论是**未发现必须停止冻结的合同偏离**，仍需最终合成验收、LOCK、真实台账和独立复算才能确认执行完成。

- 有效 batch 取实际配置512/128，microbatch8仅改变分批计算；每次有效 batch 对 Query、起点、恢复与对齐项分别采用完整有效 batch 的分母。BatteryMFormer恢复项按合法密集 future point 数平均、对齐项按样本数平均，权重100/10没有缩小成 microbatch 局部平均。旧 `target_masks` 要求每电池合法 future score 非空，且 score 是 loss 支持的子集，因此本轮每个有效 batch 的所有样本均有合法 future，`len(batch)` 与有效样本数一致。
- 预测只接收 `raw` 与 `point_mask`；source 的完整 future target 只由单独 `training_auxiliary` 读取，并拒绝在 eval 调用。新取数不调用旧 SOH/周期特征 loader。
- AMP 计数把缩放系数下降的尝试记为溢出跳过，成功次数与尝试次数分开；在默认 GradScaler 规则下符合其实际步进语义。保存恢复模型、优化器、AMP scaler、RNG、epoch/cursor及成功/跳过计数，避免把尝试数当成功更新数。
- 新 target loader 要求8个完成 source receipt 的哈希封存；每个目标前向另核 selected checkpoint 哈希。历史 P0 目标诊断独立标记，不用于修改新模型配置。
- 公开 receipt 保存配置、哈希与域级聚合；预测、标签、mask、逐电池记录和权重保存在私有缓存，不进入发布路径。
- CP 实际 encoder 路由不实例化 `ConvLayer`；BMF 实际 decoder 使用 LayerNorm。虽同一个 vendor 文件中定义了含 BatchNorm 的其他类，这两条模型路由不使用它们。未发现跨样本 BatchNorm 统计导致 microbatch 改变函数的路径；dropout 随机掩码、矩阵算子和 FP16 累积仍可能使 microbatch 版与原大 batch 版存在数值差异，不能称逐位复现。

本节是冻结前静态核验，不将未运行的训练、最终 LOCK 或恢复测试写成已完成。
