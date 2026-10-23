# 路由停止后的世界模型方法资格审查

日期：2026-10-23。范围：两篇新近原文、五份固定官方核心源码；只读文献与既有方法审查。未读取电池数组、标签、权重，未执行作者代码、模型、训练或新诊断，未操作 Git。本报告不改变任何旧 STOP、执行锁或指标。

**结论：FLAM 不具备直接迁移到当前未知未来工况预测的资格；BST 保留一个不同于旧 observer 的、可证伪的训练问题资格，但尚没有足以命名为新网络或宣称有效的电池机制。** 值得检验的是“训练期条件反向边界预测是否改善纯前缀表征”，不是再加一个世界模型名称、未来编码器或辅助损失。未来教师在 source-fit 中可以合法使用；缺少物理隐状态真值也不禁止预测研究。

## 1. 先排除重复与不合法推论

复用 [旧方法实际边界](OLD_MECHANISM_DIFFERENCE_MAP_20261023.md)、[六源码审查](LEGACY_GENERATION_AUXILIARY_BOUNDARY_REVIEW.md)、[部分观测设计讨论](VIQ_SOH_STATE_DESIGN_DISCUSSION_20261023.md)、[既有受控隐状态阅读](METHOD_CONTROLLED_PARTIAL_STATE_PRIMARY_NOTE.md)和 [observer 结果](observation_state_audit_v1/RESULT_REVIEW.md)。DreamerV3、TD-MPC2、Wasserstein Believer、Janny 的部分观测潜演化、DCL/DynCL、ICRM/GREAT、FVIMC 均不作为新发现。

旧 N6 已有未来 SOH 因子监督；SAED3 确有潜状态 rollout 和退化率积分；N45 已有 source 未来残差检索；N46 已有共享均值、前缀响应及辅助学习；observer 已检验直接观测与观测减 prior 的更新，但第100记录之后接 Direct Head，没有开放环潜状态推进。最近梯度路由审计也已停止。**这些结果既不允许换名重跑，也不证明所有训练期未来监督或所有潜状态模型无效。** 本次没有重新检查旧源码或复算旧结果，只继承已记录的覆盖范围。

**数据范围纠正：旧 L 与当前 C-native 不能混用。** 旧 L 的 canonical 第四通道为合成坐标、I 为 C-rate、存储含 float16，缺少真实逐点时钟及实测点 mask；这些限制不适用于当前 C-native 的全部字段。依[既有 source 可执行性文档](reference_context_qualification_v1/SOURCE_OOD_FEASIBILITY.md)第39–47行，C-native 标准化前 `RAW` 为 `100×2×3×150 / float32`，通道单位为 V/A/Ah，另有 bool `point_valid`、float32 `coverage`，以及 float64 的 record-local `grid_time` 和重采样来源索引/权重。当前冻结 `prepare_reference_context_inputs.py:23,251–273` 仅解码 `RAW/point_valid/coverage/soh_real/soh_encoded` 五字段，**没有消费 `grid_time`**。因此本预测器使用的是前100记录的这些提供字段；不能将“存在 record-local 时间网格”直接升级为物理时钟、真实积分或精确 IC/DV 已通过资格，也不能用旧 L 的限制否定 C-native 后续另立的有界方法资格。当前 C 标签仍是提供运行容量代理，不据模型名称改称标准 RPT 健康真值。

本段初版错误地将旧 L 的范围写作当前输入，现据上述既有文档及准备脚本的字段白名单纠正；只读文档/源码，没有打开数组、时间值或目标。本修正不改变下文 BST 的训练期监督问题资格及 FLAM 的未来潜动作信息边界。

## 2. BST：可保留的不同问题，以及不能借用的保证

**正式身份：** *The Belief State Transformer*，ICLR 2025，[正式论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/01b3dea1871f7cea1e0e6be1f2f085bc-Paper-Conference.pdf)，[作者官方仓库](https://github.com/microsoft/BST/tree/52c09a4123058d26d2550515c7a875a3e8a07350)。实际读主文 §2、§3 的任务/消融、§4 定理及附录 B.2/B.3 的反例与证明相关段落；未逐页精读全部21页。

令前缀状态及后缀状态为

\[
f_t=F(x_{1:t}),\qquad b_j=B(x_{j:T}),\quad j>t+1.
\]

训练同时预测两个缺口边界：

\[
\mathcal L=-\log T_n(x_{t+1}\mid f_t,b_j)
-\log T_p(x_{j-1}\mid f_t,b_j).
\]

推理可令后缀为空，用 \(T_n(F(x_{1:t}),B(\varnothing))\) 自回归生成，并将生成值加入前缀。**部署不必读取真实未来后缀。** 原文 star-graph 实验的目标节点本来就在前缀内，不能将其成功解释为模型能推断未知寿命或未知未来操作。

官方 `model_bst.py`：53–127 行是拼接前后状态的 Next/Prev 输出路径；133–215 行为前向/反向编码与掩码；524–642 行构造两侧目标并将缓存的梯度传回两个编码器，非永久冻结；856–909 行 `generate` 只以固定 EOS 后缀和当前生成前缀推理。另一方面，`inference.py` 123–229 行的通用封装默认从完整样本取64-token真实后缀，276–330 行支持 goal-conditioned 采样。**有合法的空后缀入口，不代表整个默认评估封装适合本任务。** 真实寿命、未来有效长度、未来终点或真实后缀不得进入新的部署接口；训练标签 mask 只用于损失合法支持，不可转成推理特征。当前快照输出头共享细节亦不宜称与论文所有设置逐项复现。

原文 Theorem 2 要求对分布支持内全部前缀—后缀组合，理想模型的 Next/Prev **条件分布完全正确**，才推出前缀表征足以表示未来联合分布。它不是有限样本、优化成功、物理状态识别或域外泛化保证。Theorem 4 的边际正确但联合依赖丢失反例有意义；然而当前逐 query MAE/MSE 的最优点预测分别只需要条件中位数/均值，**更完整的联合 belief 不必自动降低现有点风险**。

**相对旧方法的实质差异：** 本次已有审查范围内，未见“训练期跨前缀—后缀配对，并从两侧状态联合预测缺口两端”的同式实现。它不是 SAED3 的单向 latent rollout，不是 observer 的前缀下一观测重建，也不是 N46 从已观察支持误差解系数。但“已有不同目标”只排除一种同义重复，不证明首创，更不证明比普通未来教师蒸馏、同预算辅助监督或强直接预测好。

**保留的唯一问题：** 在相同前100 VIQ＋容量输入、相同 source 未来标签预算下，训练期反向边界条件目标能否使部署仅用前缀的表征，获得超出普通直接多时距监督的跨域预测价值？可证伪的关键控制必须区分“额外训练参数/梯度/目标数量”与“前后边界的条件交互”，并保留强 SOH-only 及同信息直接控制；不能只比较加模块与旧弱基线。连续容量密度、固定截止前缀和缺失支持都需要新适配，**将其改成连续 MSE 或继续接 Direct Head 后，不能直接援引原分类联合分布定理**。若只是加未来编码器辅助 MSE，不足以构成本问题的实质结构。此处只保留问题资格，不制定训练清单、不恢复旧预算。

优势：教师只在训练期使用，部署可以严格只有已观察信息；监督对象是未来依赖而非无标签的“物理命名”。风险：原证据主要来自离散语言/合成图任务；star-graph 使用大量合成序列；有限电池样本、连续缺失轨迹和纯点风险均可能不受益。对接口判断置信度高；对电池收益及论文级创新置信度低，尚无实测。

## 3. FLAM：action-free 训练不等于未知动作的前缀预测

**正式身份：** *Factored Latent Action World Models*，ICML 2026 / PMLR 306，[正式入口](https://proceedings.mlr.press/v306/wang26gs.html)、[正式论文](https://raw.githubusercontent.com/mlresearch/v306/main/assets/wang26gs/wang26gs.pdf)、[官方仓库](https://github.com/wangzizhao/flam/tree/1c707becc33e0d45411a5cb6137cd984efa7eb8b)。实际读主文 §3–5 的模型、式(6)、预测准确率协议和控制接口；未逐页精读全部23页或全部附录。不以较早 workshop 版本代替正式身份。

结构以多个可交互对象 slot 为状态，通过逆动力学由相邻真观测推潜动作，再用前向动力学递推：

\[
a_t^i\sim q_\phi(a_t^i\mid s_t^{1:K},s_{t+1}^i),\qquad
\widehat s_{t+1}^i=D_\theta(s_t^{1:K},a_t^i),
\]

\[
\widehat z_{t+1}=A(z_t,\widehat s_{t+1}^{1:K}),\qquad
\mathcal L=\|z_{t+1}-\widehat z_{t+1}\|^2+
\beta\sum_i D_{KL}[q(a_t^i)\|\mathcal N(0,I)].
\]

论文的标准多步预测评估先从 **未见测试序列的真实未来帧** 推断整段潜动作，再以这些动作递推生成。对其条件视频任务这不是泄漏指控；但它没有证明“只有前100电池记录、未知以后操作”的未来边缘预测。随机先验动作可以生成候选未来，不等于已学得实际电池未来操作分布。其后续控制还用少量真实动作标签训练动作解码器，本项目没有该预算。

`models/lam/lam_factored.py` 43–131 行冻结预训练 tokenizer 路径；207–256 行由完整图像序列提特征/slot/潜动作；384–467 行 rollout 只从初态出发，却消费已给整段潜动作；499–608 行主预测与随机动作对照区分；686–755 行对未来 slot/feature/image 计算预测损失；876–934 行 IDM 使用包括后一帧的序列。`evaluate.py` 仅核了加载、评估长度和测试入口，没有读取其 trainer 底层，不宣称全栈复现。论文的单位正态 KL 来自原文；本次未读 quantizer 底层，不认证所有选项的实际默认配置。

**直接迁移不晋级。** VIQ 三通道不是三个独立可操作对象，潜 action 不是已识别温度/工况，slot 也不是 LLI/LAM。若另学只依赖前缀的未来潜动作先验，就增加了本论文标准评估未解决的核心问题，不能把它说成已提供现成答案。这里不否定无动作潜变量预测的可能性，只否定以该论文当前证据直接启动其电池版本。接口边界置信度高；具体电池适用性未验证。

## 4. 固定资源身份与未覆盖范围

访问日官方仓库快照：BST `52c09a4123058d26d2550515c7a875a3e8a07350`（提交日期2026-08-24）；FLAM `1c707becc33e0d45411a5cb6137cd984efa7eb8b`（2026-05-25）。它们不是经认证的论文运行版本。两份 PDF SHA256：

- BST，1,413,239 B：`6f9fa743c651dd208d28a65642b834f87758b60bb5bb20b98fa4824286f90b2c`。
- FLAM，6,576,779 B：`c15c473daf8681b62f39cb23b6aaa2f56554acdbf811d00e4e5a8f8b39da8091`。

恰五份官方核心文件；下表路径相对各自固定仓库，不是本地私人路径：

|对象 / 文件|SHA256|实际核读重点|
|---|---|---|
|BST `model_bst.py`|`5fd6c7f696fd50098d8fdfa735be4fbe62d89c1ef51490cb72cff15a184ee038`|编码、配对目标、梯度回传、空后缀生成|
|BST `core_train.py`|`a845e927afe183b0e255060c842a2246dd5e74070faa8316437b68565fa0de07`|训练/验证调用、更新与选择相关段落|
|BST `inference.py`|`93222d298fedad9a93ad07e9ae99333947f380345bfe98c17edb68fa9d8c3621`|真后缀封装、goal/空后缀采样相关段落|
|FLAM `models/lam/lam_factored.py`|`959255662fe11cd66b37f294cb9541d9eaac3ca5e27be69870933c7a1ff362ee`|编码、IDM/FDM、rollout、训练损失相关段落|
|FLAM `evaluate.py`|`dd01b403007bdc7cc662f95789437c8020b1071eff56da99c35906ac70b8e6ec`|全文137行；不含未读 trainer 实现|

仓库链接：[BST 三文件目录](https://github.com/microsoft/BST/tree/52c09a4123058d26d2550515c7a875a3e8a07350)、[FLAM LAM](https://github.com/wangzizhao/flam/blob/1c707becc33e0d45411a5cb6137cd984efa7eb8b/models/lam/lam_factored.py)、[FLAM 评估入口](https://github.com/wangzizhao/flam/blob/1c707becc33e0d45411a5cb6137cd984efa7eb8b/evaluate.py)。没有读取第六个核心文件、依赖底层或完整预处理链；没有复现官方性能。下载/文本提取完整不等于逐页精读，未进行 PDF 页图目视校对。

访问异常如实保留：网页工具打开 GitHub commit API 失败、FLAM PDF 网页解析器不支持其 MIME；随后有界只读 HTTP 获取上述官方资源成功。首次本地文本打印因 Windows GBK 不能编码字符而中止，改 UTF-8 读取已缓存 PDF 成功，没有重复下载或运行作者实验。

**本轮允许写：** 一项训练期反向条件监督的可证伪问题，与一项因信息条件不匹配而不晋级的直接迁移。**不能写：** 已发现电池物理状态、已解决跨域负迁移、BST 理论保证本任务提升、FLAM 已证明未知未来操作预测、旧方法普遍无效，或已得到 CCF 级创新。任何后继正式实现与预算都需独立登记；本报告本身无训练授权清单。
