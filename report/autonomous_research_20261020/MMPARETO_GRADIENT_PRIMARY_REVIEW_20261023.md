# MMPareto：训练梯度机制与官方实现的有限精读

2026-10-23。状态：**PRIMARY_METHOD_AND_CORE_SOURCE_REVIEW_ONLY**。本次只补足近邻方法证据，不修改 `h_aux_route_audit_v1` 的科学代码、锁、三臂、192 次预算、晋级门或评分屏障，不产生训练、真实数据读取、风险计算或 outer 评估。

**结论：MMPareto 已研究多模态目标与单模态辅助目标的梯度整合，普通梯度隔离或双目标训练不能作为本项目的新颖性主张。它既不是当前 ISOLATED 的等价实现，也不证明当前 JOINT 会损伤表示。** 可以借鉴其“先定义共享参数实际收到的两个梯度，再讨论冲突”的问题表达；不能直接借用其分类实验、SGD 噪声分析或“innocent”措辞，宣称电池未见域风险不劣于强 H。

## 1. 来源、固定身份与实际阅读范围

- 正式原论文：[PMLR，ICML 2024，Wei 与 Hu](https://proceedings.mlr.press/v235/wei24d.html)；[正式 PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wei24d/wei24d.pdf)。PDF 为 14 页、1,055,692 字节，SHA256：`e571649b6e1245dd2175be90545002180bf67ddd2b871318da17cc9f67cb0bfd`。
- 作者官方仓库：[GeWu-Lab/MMPareto_ICML2024](https://github.com/GeWu-Lab/MMPareto_ICML2024)。本次 `git ls-remote` 固定 `main` 为 **`a339db39cc25b157df376b50bb894917dc6c01d6`**；官方提交页日期为 2024-06-28。完整目录 API 返回 `truncated=false`。没有 clone、checkout 或执行该仓库。
- 有限精读论文范围：§3.1–3.4（第 3–6 页）、§4.1（第 6 页）、附录 B、E（第 12–14 页）；另检查第 7 页结果表的任务与评价含义。第 4–6 页已按 PDF 技能渲染、目视核对公式 (5)、(9)、(16) 及 Algorithm 1。**不是整篇实验、所有附录或所有框架的完整复现审计。**
- 核心源码实际通读：`code/MMPareto.py` 全 348 行、`code/min_norm_solvers.py` 全 227 行、`code/models/models.py` 全文件、`code/dataset/av_dataset.py` 全 107 行、`code/utils/utils.py` 全 32 行。为核初始化，另定点阅读 `code/models/backbone.py:55–163,209–216`；启动脚本 `code/script/mmpareto.sh` 全 8 行。不将仅获取或目录浏览算作源码精读。
- 用户要求 Google；本次真实尝试打开 Google 搜索 URL，但工具返回不可访问。实际使用可用 web 搜索及 PMLR/官方 GitHub 原始来源，不声称使用了 Google 搜索引擎。

私有缓存位于本工作树 `.cache/autonomous_research_20261020/literature/mmpareto_gradient_review/`。其中保存 PDF、抽取文本、三张公式页图、固定版本源码文本、完整目录及 `ACQUISITION_MANIFEST.json`。源码只按文本阅读，**外部代码 import/执行为 0，数据/权重下载为 0**；未读取本地研究数组或 checkpoint。

|官方文件|SHA256|
|---|---|
|`code/MMPareto.py`|`a2ff5dcba97badf772396727f432556d44ed3be14499eded911877bea46eddcf`|
|`code/min_norm_solvers.py`|`8f27e27c1576f26b1bc803475ff76308c8209ed9bdc46b96403c9a276d62c366`|
|`code/models/models.py`|`96ee9ec8e2a9cc288d3efca1c51f7b6aea1eb83b92c516c77f453093dbde4e4a`|
|`code/dataset/av_dataset.py`|`f5421870e9534df4311484e1bf2fa89d590a35cabe5711be67156260e2029723`|
|`code/utils/utils.py`|`14a7168e5808c519cd2d451681d0d3f7fa87ddce3190fabf2207a67a5fd529ff`|
|`code/models/backbone.py`|`0da116cd7cb5f7797efdea78ad18bf15adc9a187b05eac9c1a18ebc5c420bc36`|
|`code/script/mmpareto.sh`|`2ccf19fd9c67e835d013e0c7812bcdb51d57b3ce0d92ef301ae9406807714944`|

## 2. 论文的训练对象：两个目标共享同一个模态编码器

论文式 (1) 为融合损失加各模态独立损失。对模态 k 的共享编码器参数，记融合梯度为 g_m、该模态独立梯度为 g_u。主文以判别分类与交叉熵为主。其二目标最小范数问题是：

\[
\min_{\alpha\in[0,1]}\|\alpha g_m+(1-\alpha)g_u\|_2^2.
\]

MMPareto 在非冲突时令 α=1/2；冲突时使用上述解。令 v=2αg_m+2(1−α)g_u，论文 Algorithm 1 的最终编码器梯度为：

\[
g_{\mathrm{paper}}=\gamma\,\|g_m+g_u\|_2\,v/\|v\|_2,\quad\gamma=1.5.
\]

因此，非冲突分支的最终量是 **1.5(g_m+g_u)**，不是当前 JOINT 的均值。其理论讨论使用较大批次梯度近似、两梯度独立与协方差比例等条件，收敛表述针对 Pareto stationarity。**这些条件没有在本项目验证；共同训练下降方向也不是新域风险、有限步 AdamW 轨迹或 H-alone 优越性的保证。** [正式论文 §3、附录 E](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wei24d/wei24d.pdf)

批判性边界：同一 batch、同一标签上的两个梯度，分别调用 backward 并不会自动建立统计独立性；当前不能据“做了梯度分离”套用它的协方差推导。连续、带缺失 mask 的容量轨迹 MSE 也没有已证实的“融合目标始终更容易、梯度及协方差更小”前提。这里不将原文假设写成本任务事实。

## 3. 公开实现的实际行为与论文差异

### 3.1 梯度、权重和数值边界

`MMPareto.py:57–209`：分别 backward 三个 CE，保存 audio/visual 编码器的融合与本模态梯度；余下 head 用三个损失直接求和的普通梯度。每模态 cosine>0 时 α=1/2，否则调用 min-norm。最终编码器按**每个参数张量** j 更新：

\[
g_{\mathrm{code},j}=1.5\max\left(1,\frac{\|g_{m,j}+g_{u,j}\|_2}{\|v_j\|_2}\right)v_j.
\]

这与论文整编码器向量的统一缩放不同。源码没有该分母为零的显式保护；这里只登记静态数值边界，**不声称已经发生 NaN 或运行失败**。`--clip_grad` 被解析，但全训练文件未调用裁剪；StepLR 被构造、保存，但文件内没有 `scheduler.step()`。[固定版本训练源码](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/MMPareto.py)

`min_norm_solvers.py:9–58,92–129` 对两个梯度直接用解析解，边界采用 0.999/0.001，而非严格 1/0。调用参数包含各参数张量和额外的 concat；相同向量重复计入使精确算术的全部二阶内积同乘 2，因此不改变该二目标最优权重，但不是一次无重复的整向量计算。[固定版本 solver](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/min_norm_solvers.py)

**本次推演：**不同张量的正缩放因子可以改变拼接梯度的整体方向。故论文对统一向量缩放的共同下降论证，不能未经额外证明自动覆盖这段逐张量实现；更不能覆盖本项目 AdamW、分别 clip 和两组优化器。这里没有执行反例实验或评价作者模型性能。

### 3.2 模型、初始化与优化器

`AVClassifier` 是两个 ResNet-18 编码器；池化得到两个 512 维向量，拼接后接融合线性分类头，同时各有独立线性分类头。真实融合和单模态读出共享编码器，**没有当前模型的 detached H 条件输入或零初始化辅助输出**。本示例 AV 路径未加载预训练权重；同文件其它未调用类的权重加载不能归到此路径。[固定版本模型](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/models/models.py#L133-L184)

ResNet 构造为 Conv Kaiming normal、归一化权重 Normal(1,.02)/偏置 0，`zero_init_residual=False`；三个线性 head 未作额外零初始化。工具函数提供 Xavier 等初始化，但本训练脚本只导入并调用 seed 设置，不能据函数存在声称它已被使用。[构造源码](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/models/backbone.py#L55-L119)，[seed 工具](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/utils/utils.py)

默认公开启动设置：seed0、batch64、50 epoch、单个全参数 SGD，lr=.002、momentum=.9、weight decay=1e−4；可选 Adam 不是 AdamW。论文附录 B 的 lr=.001 与该脚本默认有差异，启动脚本未覆盖。记录差异，不猜测作者各表实际命令，也不把公开默认当论文全部实验。[启动脚本](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/script/mmpareto.sh)

### 3.3 验证与测试边界

公开示例使用独立 train.csv/test.csv；训练随机裁剪和采帧，test 使用固定裁剪及中间帧。[数据加载源码](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/dataset/av_dataset.py#L18-L107)

更关键的是，`MMPareto.py:285–336` 每 epoch 在 `test_dataloader` 上调用 `valid`，按其融合 accuracy 提升保存 best；**这份示例没有第三个 source-validation 集，也不是训练全部完成才打开 held 目标的屏障协议。** 这只描述固定公开实现，不能由此推断未获得的原论文完整实验资产如何选模。该顺序不迁入本项目；现有 source-selection 与 held 屏障保持不变。[固定版本入口](https://github.com/GeWu-Lab/MMPareto_ICML2024/blob/a339db39cc25b157df376b50bb894917dc6c01d6/code/MMPareto.py#L285-L336)

## 4. 与本轮实际训练图的逐项差别

对照来源为当前本地执行锁 `results/autonomous_research_20261020/h_aux_route_audit_v1/EXECUTION_LOCK.json`、`src/models/h_aux_route_audit/model.py` 的只读文本及本轮预注册；不依赖任何未完成风险结果。

|维度|MMPareto|本轮锁定功能审计|
|---|---|---|
|目的|使融合主任务接受单模态辅助监督|比较合法 H 预测器与辅助残差的分工、路由及观测增量|
|共享路径|每模态 encoder 同时连融合和本模态头|aux 接 `stopgrad(H_hidden)`；LF 到 base 仅经 base 预测相加|
|base 梯度|按 cosine/min-norm 自适应整合再缩放|I：∇LH；J：0.5∇LH+0.5∇LF，权重固定|
|aux 梯度|不是本项目独立残差定义|三臂均完整 ∇LF，不乘 0.5|
|初始化|从头分类编码器和通常线性头|复用强 H 初始身份；aux 末层零初始化，起步融合等于 H|
|更新|公开例单个 SGD，未见实际 clip|两个不相交 AdamW，各自 clip1，CPU FP32|
|选模|公开例按 test accuracy 选 best|固定旧 H 的 T/tH；另按 source-selection 选融合部署输出，held 后统一评分|
|输出与外推|分类证据为主|128 查询、mask 容量轨迹回归，C-v1 代理标签|

**对当前图的代数解释，而非新增实验结果：**令 p 为 base 输出、r 为在本次 base 求导时固定的辅助修正，n 为相同有效节点数，J_p 为 p 对 base 参数的 Jacobian。对当前 masked MSE，

\[
g_J=\tfrac12g_H+\tfrac12g_F
    =g_H+\frac1nJ_p^\top\bigl(mask\odot r\bigr).
\]

它等价于该次更新让 base 面向 `target−r/2` 的 MSE 梯度；不表示全训练过程有固定伪标签。r=0 时两路一致，之后可能发生校准责任重新分配。**即使 H-only 风险改变，也不能直接称 RAW 梯度穿过 H 条件编码器、物理退化表示受损或信息丢失。** JOINT 将 LH 系数由 1 改为 0.5，也不是“保持原 H 目标，再无代价多加一个梯度”。

这个区别是对假设边界的澄清，不是在旧 416 次拟合中发现双目标冲突；旧单轨迹损失的 HM/HMR 不能事后改写成 MMPareto 的三损失训练。

## 5. 可迁移条件、优势、风险与决定

|判断|依据与置信度|
|---|---|
|可迁移：共享参数、合法单信息读出与梯度来源必须明示|方法问题已受近邻研究支持；高。当前是已有思想下的功能审计，不是网络创新。|
|可迁移：二目标梯度几何不要求必须是分类 CE|对可微回归目标也可定义内积和凸组合；这是数学可定义性，不是本任务性能证据；高。|
|尚不可直接迁移：动态 Pareto 权重、γ=1.5、噪声/平坦极小值收益|当前未验证其假设；AdamW、mask、clip、残差参数分工与原分类不同；有效性的置信度低。|
|不可主张：保护 H 的轨迹即保证融合预测安全，或共同下降即新域不劣|训练目标与目标域风险不同，且融合仍可产生有害残差；高。|
|不能据此启动新臂或修订当前 gate|本轮已锁定，外部文献补读不提供根据结果改协议的理由；高。|

优势：将“更多观测可能有益”与“额外目标怎样更新共享参数”分开，使实际梯度、合法读出和选模都能审查。劣势与风险：现有近邻已覆盖基础优化思想；本任务的域差异、容量代理、输入支持与未来操作不确定性不由梯度技巧自动解决。若本轮失败，不能将 MMPareto 名称接到同一 adapter 后当作已有新机制证据。

本次完成的是一个有限原文/源码精读交付。**没有新增模型、训练矩阵、风险结果、机制阳性结论或论文档次保证。** 下一项有信息价值的证据仍是现有预注册矩阵按原屏障完成后的强 H、I_H、I_MR、J_MR 全支持比较；不是反复追加梯度或参考诊断寻找有利解释。
