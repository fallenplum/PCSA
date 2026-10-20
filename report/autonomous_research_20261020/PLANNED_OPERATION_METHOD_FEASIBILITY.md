# 给定操作计划的前缀一致性与可组合传播：有限可行性评审

**结论：这是与旧PCSA历史外推不同的任务定义，可以保留；但“去掉BiLSTM尾部影响”“可携带状态拼接”“保证连续时间组合”本身已由因果GRU或标准受控NODE覆盖，当前不足以立项新网络。控制依赖低秩稳定矩阵也未获得超出这些强基线的必要性证据。否决当前新结构理由，保留可证伪的预测问题；不把阴性V结论扩成禁止其他预测研究。**

## 1. 哪个性质有意义，哪个性质已经平凡成立

先固定任务：同一cutoff历史H0、同一初始状态或同一初始后验，操作作为外部指定计划；修改时刻t之后的计划，不能改变t及以前的预测。这是计划**非预见性/前缀一致性**。必须比较同一物理时间下完全相同的控制路径前缀（含端点约定），而非只比较数组前几个数；插值、时间戳和全计划归一化也可能改变前缀。

root的iMOE源码核查说明BiLSTM存在计划尾部通向较早输出的路径；本次未对冻结权重做干预forward，因此只是结构可达，不声称实际影响已测得。更不能说其观察性预测非法：完整已知计划可能提示初态、类型或计划选择政策。在p(Y|H0,完整计划)任务中，这种信息可以合法有用；干预计划模拟要求固定初态后验，是另一合同。若温度只是未来实际测量值、不是可施加的环境/温控命令，干预语义也须另行区分。

| 性质 | 普通模型已解决的部分 | 未自动解决的部分 |
| --- | --- | --- |
| 计划前缀一致性 | z(k+1)=GRU(z(k),u(k),dt)，初态仅由H0给定，读出及预处理均因果时，后缀不能反传到早期输出 | 若仍用全计划pooling/归一化初始化，换GRU也不能保证；性质本身不保证预测准确 |
| 按相同离散网格分段续算 | 保存完整hidden state、静态条件与必要时钟即可与一次递推相同；不需要新semigroup模块 | 将中点预测容量Q重新当作全部状态再编码并非同一操作；标量Q未必具有Markov闭包 |
| 同一连续控制路径的时间切分/步长细化 | 唯一解的受控NODE已经满足flow/cocycle组合；连续积分而非每步一次任意GRU更新 | 实际求解器只应在数值容差内比较；步长输入给GRU不自动保证细分等价 |
| 未见操作块顺序的预测泛化 | 非线性GRU/NODE均能表达顺序效应 | 架构满足组合恒等式，不推出未见顺序准确、数据支持充分或干预因果效应可识别 |

一般受控系统应称**cocycle/分段flow组合**，不必强称自治半群：

`Φ[0,T;u] = Φ[s,T;u] ∘ Φ[0,s;u]`。

只有时间齐次、恒定控制或适当扩充时钟后，才能简化为同一控制下`Φ(t+s)=Φ(s)∘Φ(t)`。若有不确定初态，组合应传播完整状态/信念；把中点均值容量代入非线性模型，不等于对状态分布传播。常数预测器也可满足前缀一致性，所以一致性不能替代风险指标。

## 2. 唯一精读先例：Balanced Neural ODEs，ICLR 2025

Aka等，**Balanced Neural ODEs: nonlinear model order reduction and Koopman operator approximations**。正式会议身份由[论文页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6fca3ed3c54ffeae947ae668a0841ab2-Abstract-Conference.html)核实。正式§2–3的状态空间基线为`x'=f(x,u,p), y=g(x,u,p)`；B-NODE将控制逐时编码、初态由x0编码，以ODE推进潜态均值/方差，VAE约束用于降阶；推理噪声置零。§3.1明确仿真输入为`[x0,u(0:T),p]`，并指出以后到达的输入仍可继续积分。这已给出受控传播先例，不是电池全局历史head换名。[正式全文pp3–7](https://proceedings.iclr.cc/paper_files/paper/2025/file/6fca3ed3c54ffeae947ae668a0841ab2-Paper-Conference.pdf#page=3)

**信息边界：**论文主任务拥有仿真初态全状态、指定未来控制及物理参数，训练监督还包括状态轨迹；不等于用单次稀疏RPT已解决observer。它展示未见输入形式的预测，不提供当前电池稀疏监督下未见顺序泛化定理。低维潜态不因命名而成为真实健康；但独立健康真值也不是所有观察性容量预测的必需条件。[正式§3.1、§4.1](https://proceedings.iclr.cc/paper_files/paper/2025/file/6fca3ed3c54ffeae947ae668a0841ab2-Paper-Conference.pdf#page=5)

### 官方代码实际核验

原论文[官方仓库地址](https://github.com/juliusaka/balanced-neural-odes)现重定向为`juliusaka/bnode-core`；本次固定**ac61e80ee277415124fe4c89b5faf9b0dd406d45**读取4个预测相关文件。当前仓库已重构，不能称论文2025冻结版本逐行复现。

- B-NODE初态编码使用`states[:,:,0]`及可配置当前u0/参数；全控制按时刻独立reshape编码，ODE右端从当前控制取值，再调用潜态向量场，没有BiLSTM式整计划摘要。[architecture L450–516](https://github.com/juliusaka/bnode-core/blob/ac61e80ee277415124fe4c89b5faf9b0dd406d45/src/bnode_core/ode/bnode/bnode_architecture.py#L450-L516)、[右端L310–381](https://github.com/juliusaka/bnode-core/blob/ac61e80ee277415124fe4c89b5faf9b0dd406d45/src/bnode_core/ode/bnode/bnode_architecture.py#L310-L381)
- `odeint`推进完整潜态，再逐时解码；末时刻真state另编码用于loss，未作为此rollout初态或逐步teacher反馈。该函数同时算loss，会解码完整state/outputs；不能不加区分地当作只收合法部署输入的接口。当前代码可选状态差分监督，SS-NODE还包含导数预训练路径；这些不是当前稀疏RPT合同免费具有的训练信息。[积分及loss](https://github.com/juliusaka/bnode-core/blob/ac61e80ee277415124fe4c89b5faf9b0dd406d45/src/bnode_core/ode/bnode/bnode_architecture.py#L527-L692)、[SS-NODE](https://github.com/juliusaka/bnode-core/blob/ac61e80ee277415124fe4c89b5faf9b0dd406d45/src/bnode_core/ode/node/node_architecture.py)
- 控制helper支持分段常值/平滑，其注释和实现的端点表述有版本差异；以后若使用必须按实际分支固定语义。这里只核路径，不保证任何配置都可运行、也未实测数值切分一致性。[控制helper](https://github.com/juliusaka/bnode-core/blob/ac61e80ee277415124fe4c89b5faf9b0dd406d45/src/bnode_core/ode/ode_utils/get_control.py)

因此，该论文更有力地说明**受控NODE必须作为普通基线**，并没有提供当前新模块必要性的证据。

## 3. 对控制依赖低秩稳定耦合的具体否决

待评结构为`A(u)=−D−U diag(g(u)) Uᵀ`，配合`z'=A(u)z+b(u)`。它相对固定A/共同对角A确实改变了受控线性类，但本身属于受限LPV/输入条件化状态空间表述；一般非线性NODE可表示这种向量场，GRU也没有被限制为交换的离散更新。

1. **稳定性要有条件。**只有D半正定且g(u)逐项非负时，该对称A(u)才保持负半定；D至少εI时给同控制下潜态差异一致收缩。g无约束就无该保证。此性质不等于容量单调、真实老化或干预可识别，严格收缩也可能不适合持久损伤记忆，需数据支持其时间尺度。
2. **该参数式不保证非交换。**令G_i=diag(g(u_i))、M=UᵀU，
   `[A1,A2]=[D,U(G2−G1)Uᵀ]+U(G1 M G2−G2 M G1)Uᵀ`。
   若D=dI且U列正交，所有A(u)仍互相交换。一般不交换只是表达能力，不是已学会正确顺序依赖。
3. **观测到顺序效应不识别A(u)必要性。**固定A且变化b(u)的仿射flow本来就可非交换：扩展矩阵`[[A,b(u)],[0,0]]`的commutator已有非零项`A(b2−b1)`。即使温度块交换实验有明确顺序差异，也不能据此排除固定A+B(u)、普通非线性GRU或NODE。
4. **不能由commutator命名制造新意。**可能的价值只能是某种受约束模型在同信息下更省样本/更易数值传播/更能泛化到未见组合；当前没有超过普通GRU/NODE的这种证据。用新A式消除BiLSTM后缀路径，是过度解决已由简单因果递推覆盖的问题。

## 4. 与旧PCSA是否实质不同

| 既有工作 | 已查到的对象 | 计划传播任务的实质差异 |
| --- | --- | --- |
| N5/N5P/N6 | N5原完整anchor协议阻断；N5P修订后达到寿命/形状/level可预测性门槛（开发诊断），N6历史因子化融合结果混合 | 不是指定u未来路径到状态续算；不能把旧“函数basis”视为已检验受控flow。[N5](../N5_MAIN_REPORT.md)、[N5P](../N5P_MAIN_REPORT.md)、[N6](../N6_MAIN_REPORT.md) |
| SAED0 | 早期self/global reference相对编码；M1 gate失败，M3 transition operator未执行 | 既没有本轮计划前缀一致性证据，也没有可复用的已验证动力学模块。[报告](../SAED0_ARCHITECTURE_REPORT.md) |
| N43 | 不同历史K与历史曲线/工况信息条件 | 没有固定未来操作计划作为可查询输入；局部关联不是计划干预。[报告](../n43/N43_MAIN_REPORT.md) |
| N45 | 源历史key检索真实future residual value，混合预测，Gate A失败 | 是跨电池检索未来函数，不是控制计划下的可组合状态流。[报告](../n45/N45_RETRIEVAL_REPORT.md) |
| N46 | 三个已观察前缀的响应约束函数残差坐标，STOP_PRIMARY | 不是依据后续u推进状态；不能以新动力学词汇复活PRFA/GLS独立主张。[研究报告](../n46/N46_RESEARCH_REPORT.md) |

**问题层面有差别，但换信息预算不是模型创新证明。**当前未知未来u的边际预测仍合法；计划条件/干预问题必须另外声明谁提供可施加计划、初始信息固定什么、哪些输出可评分。无需先拥有完美健康标尺才能做观察性预测，但不能从观察性计划拟合自动推出干预效应。

## 5. 最小可证伪内容与当前决定

若以后独立立项，真正剩余的问题只能是：**在相同初始可得信息、同一操作路径定义下，简单因果GRU与受控NODE已经满足结构一致性之后，为什么仍不能泛化到训练中未组合过的操作块？**需要的是针对记忆/状态闭包/可变时间分段的具体失败证据，而不是再证明BiLSTM有后缀通路。

最低反证原则：若因果GRU已解决目标风险，则无需新结构；若仅连续步长细分不一致而标准NODE已解决，也无需新结构；若只显示低秩A比双向头更因果，仍不足。任何后续方法都必须同时评预测风险和一致性，固定同一信息预算、保留未改善电池，不用仅常数flow也能通过的结构指标自证。

本轮**不通过新网络立项**，只保留上述不同任务的可验证性。没有生成fit清单、实现候选网络、forward、读取电池数据或旧outer；没有Git操作。此否决针对现有理由，不把未完成的可组合泛化验证写成阴性实验。

## 来源与深度

日期2026-10-21。正式PDF30页、4585793B，SHA `6fa3b8331d3c857f75305b1ab6d17e320988dd1cf44f374b69338ec50a851f74`；精读§2–3、初态/控制信息分解及训练，目视p5公式。4份固定官方源码合计139604B，SHA清单保存在私有文献缓存；无数据集/权重/官方实验下载运行。论文身份、已读源码信息边界及上述矩阵代数为高置信度；当前数据支持未见顺序预测或新结构必要性的结论为未验证。未增加第二篇精读或拿under-review文献充正式先例。
