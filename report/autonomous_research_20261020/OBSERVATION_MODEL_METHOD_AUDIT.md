# 健康观测模型与未来轨迹：方法迁移审计

日期：2026-10-20。范围限定为两篇已正式接收的2024–2025顶会论文，不扩展文献集合、候选或训练矩阵。未运行官方实验、未下载模型/数据集，未读取正在执行的C基线中途排名，未修改冻结代码或锁。本文件是新增只读研究结论。

**结果：一篇取得正式全文与可读官方预测核心；另一篇只能核正式论文及其内嵌示意代码，未找到可核验的官方可执行核心，因此不列为合格代码迁移候选。两篇均没有直接证明“稀疏RPT足以识别跨协议真实健康并严格前缀长期预测”。**

## 1. 本质上需要区分三个对象

非标准运行记录中的容量/电压并不天然等于标准健康。一个待检验的建模表述是：

\[
  dh_t/dt=f(h_t,u_t),\quad y_i=g(h_{t_i},u_i,m_i)+\epsilon_i,
  \qquad Q_j^{RPT}=q(h_{t_j})+\eta_j.
\]

这里h是假设的健康状态，u是可观测工况，m是测量协议；不是已被当前数据识别的物理量。f描述状态怎样变化，g描述在何种条件下看见什么，q以真正标准RPT提供标尺。把运行记录中的max-Ah直接当Q_RPT，或者仅通过重建y给latent命名为健康，都没有完成这一区分。

仅拟合观测时，潜态可经可逆坐标变换而给出相同观测分布。少数RPT可约束其部分尺度，却不自动确定未测区间或未来动力学。未来u未知时，预测必须解释为按某一协议延续假设、或对未知工况分布平均的预测；不能把真实未来u当免费输入。

## 2. 合格到“方法边界参考”的一篇：pproc-dyn，ICLR 2025

**Iakovlev、Lähdesmäki，Learning Spatiotemporal Dynamical Systems from Point Process Observations。**

- [正式会议记录](https://proceedings.iclr.cc/paper_files/paper/2025/hash/b35df4ede4411f6831b94452bb98e43b-Abstract-Conference.html)
- [正式21页论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/b35df4ede4411f6831b94452bb98e43b-Paper-Conference.pdf)
- [作者arXiv v2，2025-02-08](https://arxiv.org/html/2406.00368v2)
- [官方仓库](https://github.com/yakovlev31/pproc-dyn)
- 已读官方核心：[model.py](https://raw.githubusercontent.com/yakovlev31/pproc-dyn/main/stpp/model.py)、[test.py](https://raw.githubusercontent.com/yakovlev31/pproc-dyn/main/experiments/_burgers1d/test.py)、[train.py](https://raw.githubusercontent.com/yakovlev31/pproc-dyn/main/experiments/_burgers1d/train.py)、[interp.py](https://raw.githubusercontent.com/yakovlev31/pproc-dyn/main/stpp/interp.py)。

**紧凑方法证据。** 已读正式§3–§5、Appendix A–C。初始不规则时空观测经encoder得到z0分布，自治ODE推进z，位置解码器生成场u，再分别输出mark均值和采样强度。ELBO包括mark似然、点过程似然及初态KL。正文§4.4明确仅初始时间窗为context；测试核心从context编码后求ODE，再在已知查询(t,x)读取预测，未来y仅作误差。正式Table2中去掉点过程对mark MAE几乎无影响。因此它支持“观测与动力学分开”的接口，但不支持采样强度模块对本任务必需。论文没有健康/RPT标尺识别定理，也未解决未知未来协议。

### 实际输入与执行边界

|核验项|读到的证据|可迁移范围|
|---|---|---|
|前缀与未来|正式§4.4/Appendix A按初始时间窗取context；模型调用traj.context，测试future y未进入encoder或ODE|给出合法prefix预测接口；data.py/完整切分helper未成功读取，不声称已审完实际数据边界|
|未来控制|所读核心自治dyn(z)，没有future control参数|这不等于学会未知工况因果效应；把位置x改名为未来温度/倍率会改变信息预算|
|插值|在模型从前缀求出的稀疏ODE状态间插值，非对未来真实y插值|不能因代码出现interpolate就判为未来标签泄漏；也不能把数值插值当新增预测信息|
|观测与状态|独立mark decoder与intensity；mark likelihood使用固定噪声尺度|未建标准RPT观测器；学到的field/latent不是已识别电池健康|
|缺失机制|观测事件强度依赖系统状态，部分数据由这种规则模拟采样|电池记录或RPT调度可能由试验计划/人员决定；不能无证据假设同一state-dependent Poisson过程|
|真正必要的组件|正式Table2移除point-process项，mark MAE基本不变|不能只凭“采样不规则”立项强度网络；该负结果必须保留|

官方核心训练用`Normal(mu_hat, sig_y).log_prob(y)`；测试使用初态分布均值，代码将原本的抽样行注释。因此论文的后验积分与当前读取测试实现的点估计也应区分，不能直接宣称具有已校准的不确定性。均值预测是否可转移，仍须在目标合同下实测。

代码访问为核查时main页面，未固定commit，也未形成下载源码SHA；不能称严格复现。OpenReview验证页后改读正式ICLR论文集。部分data/encoder/dynamics/helper源码链接缓存缺失，另一次只读小文件请求被本地网络沙箱拒绝；未规避限制，不伪称这些文件已核验。

## 3. 未通过代码资格的一篇：GIN，NeurIPS 2024

**Hashempoor、Choi，Gated Inference Network: Inference and Learning State-Space Models。**

- [正式会议记录](https://proceedings.neurips.cc/paper_files/paper/2024/hash/44cb9aa2897a288f7e6d9dd66659d523-Abstract-Conference.html)
- [正式38页论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/44cb9aa2897a288f7e6d9dd66659d523-Paper-Conference.pdf)
- [作者出版物页面](https://hamidreza-hashempoor.github.io/blog/index.html)：该项显示code link文本，但核查时没有可跟随的代码URL。

**紧凑方法证据。** 已读§3–§6与Appendix A.8–A.11。encoder将高维观测转成低维观测及噪声，状态依赖权重组合多个转移/发射矩阵，GRU近似Kalman与smoothing gain。滤波是p(x_t|o_1:t)，平滑是p(x_t|o_1:T)；后者使用t之后观测。主要缺帧任务随机删除序列一半图像，恢复时可看缺口之后图像，属于插补而非只观察开头后的长期预测。物理状态监督属于原任务可得的训练信号，不等于本项目已拥有稀疏RPT标尺。Appendix A.11内嵌示意代码不足以核完整实现；未取得官方可执行核心，不列合格迁移模块。

这里没有指控原论文违规：全序列平滑在其定义的任务中合法。若以后以训练集平滑后验作为teacher，部署student必须另证只用prefix且不依赖future teacher。当前不能直接把该模型的插补分数或平滑状态估计作为电池严格prefix预测证据。

## 4. 与已有工作的实质差别

|对象|信息或方法对象|不能借用的结论|
|---|---|---|
|N46前缀响应适配|由同电池前缀响应估计共享预测器残差修正；不是学习测量协议条件下的发射模型|早期支持拟合更好不推出后期健康更准；ODE/滤波换名不能恢复已停止的独立有效性主张|
|近期冻结reference readout|参考读出给原预测加修正，证据主要对应全未来平均偏差|既不校准到独立RPT健康，也不识别工况导致的观测偏差；不能称已修复健康观测过程|
|Joule 2025 Diagnostic-free onboard battery health assessment|能源审计已核到外部半电池OCP、低率曲线等训练监督/先验和受物理约束状态|这些监督不是免费信息；不能把其latent含义搬给仅max-Ah标签的通用SSM|
|Nature 2026 Discovery Learning|能源审计区分了恒流RPT上的SBI、物理特征和已知设计/工况的代理学习|稀疏RPT监督与任意运行记录不是同类标签；50EFC前后RPT插值不自动满足严格50前缀|
|pproc-dyn|不规则观测过程与自治latent dynamics联合建模|没有健康标尺或控制变化识别；自身消融未支持点过程对mark预测必要|
|GIN|有观测更新的滤波/全序列平滑与缺帧插补|需要未来观测的后验不能拿来作为无未来观测的部署健康或长预测|

能源两篇的公式/代码核查深度以各自审计为准：Joule见[LITERATURE_PROBLEM_EVIDENCE.md](LITERATURE_PROBLEM_EVIDENCE.md)；Nature正式文献为[Zhang等，Nature650:110–115，2026](https://www.nature.com/articles/s41586-025-09951-7)，可读方法依据为[正式SI](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41586-025-09951-7/MediaObjects/41586_2025_9951_MOESM1_ESM.pdf)与作者v2。方法侧没有重复宣称读到其受限Code Ocean实现，详见[DISCOVERY_LEARNING_PRIMARY_AUDIT.md](DISCOVERY_LEARNING_PRIMARY_AUDIT.md)。

## 5. 可以迁移的约束与尚未成立的假设

若后续探索RPT监督的健康观测模型，至少需在信息合同中固定：

1. **运行观测和健康标签分开。** 明确哪些是真正标准RPT，哪些是不同温度/电流/DoD条件下的观测；u对观测g和退化f的影响可能同时存在，强制域不变不一定正确。
2. **训练监督和推理输入分开。** source电池的未来RPT可合法作训练标签，但不能用它插值生成目标电池的前缀输入、早期状态或条件。目标未来RPT/真实future control不得进入student推理。
3. **滤波、平滑与开放环预测分开。** 截止K的filter可用o_1:K；训练teacher可在source完整序列上smoothing，但长预测只能推进已预测状态，不能每步用真实未来观测做更新。
4. **观测重建和预测增量分开。** 仅降低观测重建或RPT支持误差不够；必须检验后续RPT/轨迹留出的风险，并与同信息直接函数比较。这里不登记新的训练矩阵。
5. **不使用无证据的复杂度。** 目前不支持直接添加点过程、GRU Kalman gain或更大attention。先证明实际测量异质性、标准RPT支持与可验证的条件增量，再谈哪个主要模块必要。

优势是把状态变化、条件观测和监督标尺分别约束，能避免继续将域偏差修正讲成退化机理。风险是标准RPT很稀疏、协议与老化共变、缺失机制和未知future control均可能留下不可识别性；预测优于基线也不能单独赋予电化学因果含义。

**置信度：**正式论文身份、所列已读核心的敏感信息边界为高；pproc完整数据helper边界为未完全核验；将两种方法迁入电池后获得健康识别/长预测增益为低、待验证。仅找到一篇可审官方预测核心，未以第二篇缺失代码凑数，也未提出新模型有效或新颖性主张。
