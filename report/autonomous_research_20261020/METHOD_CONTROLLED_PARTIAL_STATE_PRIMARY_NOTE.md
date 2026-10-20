# 部分观测与已给控制：一次有界原文核查

2026-10-21。**结论：找到真实近邻，但不支持现在移植为新电池模型。** 当前144次资格训练进行中；本审没有读取其OOF误差、真实数据或权重，没有fit/forward/Git，没有修改冻结文件。只读1篇方法，未生成下一轮矩阵。

## 原文与实际结构

Avalos等，**The Wasserstein Believer: Learning Belief Updates for Partially Observable Environments through Reliable Latent Space Models**，ICLR 2024正式论文。已读[官方主文1–9页](https://proceedings.iclr.cc/paper_files/paper/2024/file/d0261e5705d6ec8d54fa1b3c22b69baf-Paper-Conference.pdf)；完整PDF40页，不声称附录证明全部精读。

其对象是POMDP：先前信念b、已执行动作a、新观测o′共同更新下一信念。Eq.3可写成：

`p−(z′)=∫Pθ(z′|z,a)b(z)dz;  b′(z′)=Oθ(o′|z′)p−(z′)/∫Oθ(o′|v)p−(v)dv`。

Eq.5用Wasserstein约束信念误差；实际Eq.8采用反向KL代理，而不是笼统“加入Wasserstein loss”。实现的核心项为 `E_q[log q(z′)−log E_b Pθ(z′|z,a)−log Oθ(o′|z′)]` 加归一化项。理论比较的是训练策略分布下的值函数，不能直接改称未见操作下长期容量MAE保证。[正式原文](https://proceedings.iclr.cc/paper_files/paper/2024/file/d0261e5705d6ec8d54fa1b3c22b69baf-Paper-Conference.pdf)

固定官方提交`d0525dacd92dfe828a1049925bc8a27df6f738bd`中，`belief_worker.py`的sub-belief更新是：观测编码、动作编码、`stop_gradient(β)`拼接，经前馈网络输出新的β；再由条件自回归分布生成信念。递归存在，但默认不做BPTT；源码也有可选GRU支路，不能把整个仓库说成不存在GRU。[核心更新与KL实现](https://github.com/raphaelavalos/wbu/blob/d0525dacd92dfe828a1049925bc8a27df6f738bd/modules/bwu/belief_learner/workers/belief_worker.py)

StatelessCartPole配置实际为β维128、sub网络一层128、MADE两层128、latent大小5，`use_gru=false`；transition配置为两层128、LeakyReLU。这是一个任务的配置，不能泛称全部实验相同。[配置](https://github.com/raphaelavalos/wbu/blob/d0525dacd92dfe828a1049925bc8a27df6f738bd/modules/bwu/belief_learner/config/stateless_cartpole.toml) 自回归实现使用条件MADE与Logistic→shift/sigmoid的松弛分布，离散版本为自回归Bernoulli；不是普通高斯均值头。[分布实现](https://github.com/raphaelavalos/wbu/blob/d0525dacd92dfe828a1049925bc8a27df6f738bd/modules/bwu/belief_learner/networks/autoregressive_bernoulli.py)

## 信息边界：两项不能省略的差别

|阶段|该论文/代码实际需要|当前Kim任务的边界|
|---|---|---|
|训练|Assumption 1：真实环境状态可见；同时学习状态/观测重构、转移与奖励。代码`compute_loss`明确接收state、next_state并拆出真实状态和观测|Q与DI是提供的部分观测，不能自行命名为完整健康状态。只监督未来容量，不具备该全状态教师预算|
|执行|更新器输入上次信念、动作和**本次新观测**；不需要真实隐状态|固定cutoff之后不能输入未来实测容量/DI。它是在线滤波与控制论文，没有直接完成无新观测的20槽开放环容量预测验证|

[官方实现的训练接口](https://github.com/raphaelavalos/wbu/blob/d0525dacd92dfe828a1049925bc8a27df6f738bd/modules/bwu/belief_learner/wae/mdp/wae_bmdp.py)。Assumption 2还使用可观察reset的episodic过程；不能借“换一块电池”直接认证相同定理条件。没有新观测时，合法做法只能用Pθ传播预测先验并边缘化读出，不能把未来观测换名teacher输入；**这是可推导的改造边界，不是该论文已验证的电池结论。** 缺完整隐态真值不禁止一般预测学习，只限制原保证的直接迁移。

## 唯一可保留的结构思想与否决项

**只保留“受控先验传播与观测校正分离”这一思想。** 观测只能在已观测前缀更新信念；未来固定计划只推动先验。它有助于区分DI在消除初态歧义，还是在改变动力学；目前尚未观察OOF错误，二者都只是待证解释。

- 相对普通GRU：显式概率信念、观测似然与更新一致性目标是区别；GRU也能编码分布参数，不存在“GRU天然不能表达信念”的证明。
- 相对Kim 2025：Kim是当次Q/DI初态→计划GRU→未来DI→RF容量；本方法学习概率观测模型并在线校正，但额外状态/奖励监督与执行反馈不同，不能把性能归功于同信息结构。
- 相对经典LPV：`z′=A(u)z+b(u)`已经能区分估计与传播；WBU的概率非线性模型不是低秩A、稳定传播或非交换结构的新证明。滤波分解、自回归分布和前馈更新本身均非可重新主张的创新。

**优势：**把观测误差与传播误差的角色写成明确概率接口，且训练/执行特权信息边界可查。**风险：**全状态教师、持续观测反馈、策略分布与回报目标均不同；移除这些条件后不能继承保证。当前不搬运MAF/模块拼接、不增模型；等强基线的真实失败证据完成，再决定是否存在值得解释的预测结构问题。置信度高：已核公式/代码/监督边界；低：对本任务的性能与新颖性，尚无实验支持。

## 有界访问记录

共3条真实搜索字符串（2+1批），随后仅导航本篇一级来源；未扩搜第二篇。OpenReview主PDF/API403、普通shell网络10013均保留为失败事实；ICLR官方proceedings成功。正式PDF3022460B，SHA256 `b94a74745cd90815b2f99a4ab37571e7ab587b7a07fbc028dacb4948431da156`。从官方提交只下载6个源码/配置，共140174B，未运行；包含categorical替代支路，未追读整个依赖库。此为当日官方仓库head的固定快照，不认证论文提交时版本或逐位复现。代码manifest SHA256 `4870852f783e6e3d824d7a9cf8f1d341319786b8c379f2465dc4b37cbd6bbfc4`。缓存为新的`controlled_partial_state_primary_20261021`文献命名空间；数据、checkpoint与正式锁未打开或改动。
