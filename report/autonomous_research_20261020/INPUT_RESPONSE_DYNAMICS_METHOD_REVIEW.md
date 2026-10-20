# 条件输入—响应动力学方法核验

核查日期：2026-10-21。性质：正式论文及官方核心源码的只读研究；新增训练、模型前向和电池数值读取均为 **0**。不是执行锁、训练矩阵或新颖性认证。

**结论：找到一个可有限迁移的前缀反馈子算法，以及一个不适合直接迁移的环境不变算法。没有找到可直接移植并保证解决当前电池问题的完整网络。** 下一步仍应先证明：给定容量标量历史及已观测激励、温度、年龄和暴露，运行电压响应是否具有可迁移的条件增量。论文机制不能替代这项证据。

## 1. 正式身份、读取范围与版本

|方法|已核正式记录|实际读取范围|固定官方源码|
|---|---|---|---|
|Feedback Neural Networks，FNN|Jia等，**ICLR 2025**，[正式记录](https://proceedings.iclr.cc/paper_files/paper/2025/hash/414c66b8a5fa4897edf49db7ff6a7550-Abstract-Conference.html)、[正式PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/414c66b8a5fa4897edf49db7ff6a7550-Paper-Conference.pdf)|取得27页PDF；读方法§3–4、实验§5及附录A.2–A.5相关部分；视觉核验第3页公式。不是逐页精读全部补充。|[作者项目](https://sites.google.com/view/feedbacknn)链接的[官方仓库](https://github.com/JIAjindou/Feedback-neural-network)，commit `395154347267c7088fcdcecd89f6df1355758117`|
|Disentanglement of Invariant Functions，DIF|Gui、Li、Ji，**ICML 2025**，PMLR267:20662–20693，[正式记录](https://proceedings.mlr.press/v267/gui25a.html)、[正式PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/gui25a/gui25a.pdf)|取得32页PDF；读§2–3、§5相关实验、表2、限制，以及附录C.1–C.2、E.1–E.2；视觉核验第3页因果图。不是逐页精读全部附录。|[论文指定的官方代码](https://github.com/divelab/AIRS/tree/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenODE/DIF)，commit `594e8bad8cd0b24a207c818e09b39ccc0aebcd4d`|

PDF SHA256：FNN `868e84a6e37062c57291610af4e8da22a7d5a014933f2101bb4c6db3bb1369fc`；DIF `c69b15131c09acb53ae12abecdf0eba2ca84d83d75fa104eda13611c78bd8d92`。缓存只含论文、源码及仓库元数据；未下载数据或权重，未运行作者仓库。所读源码逐文件SHA记录在本地文献缓存清单。

## 2. 可有限迁移：FNN的前缀响应创新反馈

原论文 *Feedback Favors the Generalization of Neural ODEs* 的核心不是更大的ODE。已观测状态与内部观测器之差修正导数：

\[
\widehat f(t)=f_\theta(x(t),u(t),t)+L[x(t)-\widehat x(t)],\qquad
\widehat x_k=\widehat x_{k-1}+T_s\widehat f_{k-1}.
\]

可将线性反馈换成小网络；作者先训练名义动力学，再固定它、以模拟器域随机化数据训练反馈。多步采用级联预测和衰减增益。定理在全状态反馈、残差有界等条件下给观测误差界；离散实现还要求相应稳定条件。**它没有证明不完整电池观测能识别健康，也没有保证停止观测后的远期容量。** 大增益会放大噪声。[原文§3–4、A.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/414c66b8a5fa4897edf49db7ff6a7550-Paper-Conference.pdf)

实现核验：

- [线性反馈](https://github.com/JIAjindou/Feedback-neural-network/blob/395154347267c7088fcdcecd89f6df1355758117/toy_example/linear_feedback.py)第368–392行：每个预测起点先用**当前**实测状态，后续预测层使用前一层预测与内部观测器状态。不能据此指控其在同一rollout中偷读未来真值。
- [非线性反馈训练](https://github.com/JIAjindou/Feedback-neural-network/blob/395154347267c7088fcdcecd89f6df1355758117/toy_example/neural_feedback.py)第212–263行：优化器只管理反馈参数，以随机化轨迹的下一步残差监督；名义ODE在这一脚本中没有被优化。没有照搬源码末尾建议的反复重跑。
- [真实物体测试](https://github.com/JIAjindou/Feedback-neural-network/blob/395154347267c7088fcdcecd89f6df1355758117/irregular_object/testing.py)第277–297行亦从当前真状态开始，未来状态用于评分。这里的“irregular object”指物体，不是已解决不规则观测时间；实际代码用固定采样步长。
- [MPC反馈](https://github.com/JIAjindou/Feedback-neural-network/blob/395154347267c7088fcdcecd89f6df1355758117/quadrotor/mpc/solver.py)第163–267行显式接收控制量并规划未来控制。它与未知未来工况的电池边际预测不同。

**可迁移的窄问题**：在截止前，用当时已可用的电流/温度及此前响应预测本次电压响应，形成“实测响应减去条件响应预测”的创新量，作为前缀表示的更新信息；不能先把本次电压送入预测器重建自身，再称为预测创新。到截止时冻结这一表示。这里只借用反馈子算法，不预设网络层数，也不把截止后的电流、温度或电压交给容量预测器。未来容量仍对未知后续操作做数据分布下的边际预测。

|优势|劣势及必须满足的观测假设|
|---|---|
|把“曲线不同”收窄为“在已观测激励条件下，响应预测还缺什么”，比直接给RAW更具体。可在完全已观察的前缀中计算。|需要时间、激励、温度与响应对齐，且有足够激励支持。仅V/I/T并非原论文可直接反馈的完整Markov状态。引入潜态或不规则时间更新将是新适配，原定理不随之成立。|
|测量—预测不一致可显式保存，而不是把早期曲线直接改写为未来修正。|创新也可能来自SOC、传感器偏置、温度滞后或协议识别。它不是健康残差的真值；削弱响应误差也不等价于提高容量预测。|

迁移**逻辑可行性置信度：中**；“能带来容量增益”的证据评级：**低，尚未实验**。观测器与创新反馈有长久先例，不能把这个概念本身写成本项目创新。

## 3. 不直接迁移：DIF的环境独立不变函数分支

*Discovering Physics Laws of Dynamical Systems via Invariant Function Learning* 从观测前缀推断函数嵌入，拆为内在项与环境项，由超网络生成导数网络参数。环境对抗器促使内在嵌入不含环境信息。关键目标是恢复**移除环境效应后的反事实动力学**，例如去掉摩擦后的摆，而不是仅提升真实环境中后续轨迹。训练使用完整观测状态的数值导数，测试积分；其因果模型对内在因素、环境与初始状态的独立性有明确假设。表2还显示：真实完整轨迹由完整函数预测更好，不变函数更适合其反事实目标。[原文§2–3、表2、C.1、E.2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/gui25a/gui25a.pdf)

实现核验：

- [模型](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenODE/DIF/CEL/networks/models/invariant_func_enc_MI.py)第102行只将`y[:, :input_length]`送入函数编码器；第171–187行明确区分`inv`与`combine`分支，后者使用内在和环境嵌入之和。
- [训练和评估](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenODE/DIF/CEL/experiments/invariant_func_encoder_MI_exp.py)以`dy`训练导数，另有环境判别与对抗损失；评估可以切换为模拟器生成的不变轨迹。不能把这个反事实标签当成电池已有的健康真值。
- [导数构造](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenODE/DIF/CEL/data/datasets/series_dataset.py)第162–182行采用平滑有限差分等选项。完整轨迹监督只发生在训练数据，并不等于其前缀编码器读取测试未来。
- [官方说明](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenODE/DIF/README.md)明确默认配置含占位设置，论文结果用额外搜索配置；本次没有运行或宣称复现。

**不迁移的具体算法**是“对温度/协议作环境对抗后，仅用不变函数分支预测真实未来容量”。温度和电流历史既会改变瞬时电压，也会改变真实退化；历史健康与使用环境不保证独立。没有相应观测结构与反事实验证，抹去环境可能删掉我们要预测的容量变化。V/I/T也不等于作者已观测的完整动力学状态。

优势是把“真实完整轨迹”与“去环境反事实轨迹”分开，防止任务偷换；风险是将环境独立误叫作健康解耦或跨域因果识别。**不适合直接迁移的判断置信度：高**；这不否定DIF在其原任务有效，也不排除其完整函数分支可作普通条件动力学参考。

## 4. 与既有路线的实质差别

|已有路线|本次具体差别与不能借用的结论|
|---|---|
|N36自身差分、参考调制、参考读出|N36减去本电池早期参考；FNN启发的是减去**由已观测激励条件化的动态响应预测**。前者的旧L收益不能证明后者有效，后者也不能仅换名称复用旧结论。|
|NeurIPS2024 NeuralODE函数编码|已读方法用支持转移估计基函数系数，并在控制任务中读取未来action；FNN核心是内部观测器与创新反馈。这里仅考虑截止前响应编码，不移植其控制rollout或未来action预算。|
|ICLR2025 DCL|DCL用当前—下一状态的对比转移约束；本次FNN子算法用显式响应预测误差更新观测器。不能借DCL潜态识别定理给电池反馈状态命名，也不能按未来误差选择路由。|
|普通CDE或attention|CDE处理输入路径的连续时间驱动、attention处理观测聚合，并不自动构造条件响应创新；它们可作实现组件，但不是这里的机制证据。FNN本身也没有解决本数据的不规则采样合同。|

## 5. 下一步研究资格，而非新增实验授权

先比较给定标量容量历史、已观测年龄/暴露/温度/激励之后，运行电压本身是否提供增量。如果简单RAW汇总或局部编码器尚未给出跨条件支持，不因上述论文而提前注册复杂反馈网络。即便响应创新可预测，仍须区分它是在编码测量函数、协议代理，还是提供未来容量的条件增量。

**可以写**：近年正式方法提供了“显式条件响应创新”这个受限研究切口，并揭示“去环境不变动力学”与当前真实容量预测不是同一个目标。**不能写**：已识别不可观测健康状态、已实现工况与退化因果分离、已证明跨电池泛化，或模型先进即可达到CCF B/A水准。
