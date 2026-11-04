# PCSA：固定未来Flow的状态推断 × 条件骨干对照 V1

日期：2026-11-04  
状态：**待执行研究方案；本对话没有训练新模型或运行私有checkpoint。**  
仓库：`fallenplum/PCSA`  
基点：`c0ea08b098fbcea6eff38961c591f2ca3a9c0415`  
建议分支：`codex/common-flow-state-encoder-factorial-v1`

## 0. 决定和执行范围

本轮起点—变化坐标实验已完成16次新增训练；观测器目标四域MAPE由9.467861%变为9.644065%，pooled由9.749989%变为9.774807%。保留原BOTH双目标及O-MULTI，不晋级COORD，不调其权重，不把负交叉项当成已确认的模型缺陷。

下一步不是发明新损失或提高网络复杂度，而是完成一个尚未隔离的结构问题：**在相同r16未来状态、相同Flow、相同读出与多前缀双目标下，观测器的预测—校正状态推断是否优于常规池化状态映射；这种作用与跨记录条件编码器Mamba/Attention有无交互？**

固定24次新增训练、8个已有控制复用，共32个核心评价单元。全部24次在有限验收后连续执行到结果交付。不设以第一个种子结果决定其它单元是否运行的门槛。不自动补种子、替换目标域、增加损失、进行预训练或新超参数搜索。

本轮是结构归因，不是提前授权宣称新电池Mamba算法；不检验“所有Flow是否优于所有直接预测”，也不检验全网有无Mamba。

## 1. 必须保留的上一轮证据与理论修正

读取：
- `report/anchor_change_coordinates_v1/FINAL_RESEARCH_ANSWER.md`
- `report/anchor_change_coordinates_v1/FINAL_EVIDENCE_REVIEW.md`
- `results/anchor_change_coordinates_v1/PRIMARY_RESULTS.csv`
- `scripts/anchor_change_coordinates/losses.py`
- `scripts/state_dynamics_shared_flow/model.py`
- `scripts/multiprefix_signal_confirmation/{model,train}.py`
- 既有FAIR配置、旧MULTI选模、scaler、标签支持和数据身份索引。

原目标中存在 `e_y=e_a+e_d`。单未来点的原辅助目标是 `e_a^2+(e_a+e_d)^2`；COORD变成 `2e_a^2+e_d^2`。这改变了误差度量，不是保留风险不变的纯坐标变换。在 `(a,prediction)` 坐标原损失本已分开；输出Hessian的对角化依赖坐标，不能推导共享参数梯度正交。

另一个自洽反例：假设真实起点和未来标签有相互独立的零均值测量噪声epsilon_K和epsilon_n，那么变化标签噪声为epsilon_n-epsilon_K，和起点标签噪声的协方差等于 `-Var(epsilon_K)`。这说明负相关可由标签构造产生，不必意味着网络错误利用捷径。**这是理论反例，不是本数据的噪声模型已被识别。** 不据此添加新协方差损失。

本轮沿用原BOTH，不再进行COORD、PCGrad、损失权重或标签去噪搜索。已有效的三种子多前缀结果和所有域/时距反例完整保留。

## 2. 与文献及旧实验的区别

DBLoss（NeurIPS2025）的具体方法是预测区间EMA趋势/季节分解；其附录C明确使用分量高度独立的假设。这不是对任意起点/变化标签都适用的改进定理。我们没有证明起点和变化独立，也不把这次负结果解释为反驳其论文。

RKN（ICML2019）已有潜在空间预测/观测更新。Mamba-2（ICML2024）建立特定SSM与结构化注意力的关系。因此“有状态”“预测后校正”或“采用Mamba”本身不是本轮原创主张。

旧O-MULTI与旧P-MULTI除了历史聚合，还不同在r16/r64、mu约束、未来读出是否接显式时间/参数，以及活跃参数总数。当前归因矩阵统一未来接口，保留旧P-MULTI为历史参考，但不拿其129509参数/旧头直接充当新PM16。

原文入口（这里只记录实际核对范围，不声称全面精读全部相关文献）：
- DBLoss方法3.1–3.3及附录C：https://arxiv.org/html/2510.23672v1
- Mamba-2正文及结构框架：https://arxiv.org/html/2405.21060
- RKN官方论文页，背景定位：https://proceedings.mlr.press/v97/becker19a.html

## 3. 数据合同：不再改变问题

1. 输入仅最早100条provided records的VIQ `[B,100,2,150,3]` 与boolean point_mask `[B,100,2,150]`。
2. 不输入SOH、真实SOH100、温度、材料、规定倍率、协议ID、dataset ID、额定容量数值或未来长度。
3. source训练允许原已授权的SOH监督，含K40/60/80/100合法起点，标签只在loss中使用。
4. 四个目标域固定HUST、RWTH、ISU_ILCC、MATR；每折source仍为其余九来源，沿用原电池名单。
5. 沿用原train-only scaler、V1.1合法支持、128个 `round(linspace(101,5000,128))` query和query插值评分。
6. 输出encoded SOH；仅评分时 `native=.8+.2*encoded`。不重复编码、clip或校准。
7. 继承静态容量阈值影响相位mask的上游限制；不声称整条预处理链完全无元数据。当前任务不重审全库加工链。
8. 四域target已有研发曝光；source 191次context出现只有56个提供ID；新训练seed不是新测试电池。

## 4. 精确四臂矩阵

|简称|初始状态推断|跨记录条件骨干|未来端|动作|
|---|---|---|---|---|
|OM16|原非共享r16观测器|原两层Mamba2|统一r16 Flow/decoder/anchor|复用原O-BOTH的8单元|
|PM16|近似同容量mean+last映射|同一Mamba2|同上|新增8单元|
|OA16|同一非共享r16观测器|原AttentionBlock两层|同上|新增8单元|
|PA16|同一mean+last映射|同一AttentionBlock两层|同上|新增8单元|

四折×seeds3407/2024。局部循环内前端Mamba在四臂完全保持；Attention只替换跨记录条件路径。历史/未来硬共享关闭；OA16对应旧C-AU的结构，但必须使用MULTI训练，不能复用旧SINGLE成绩。

OM16复用当前COORD对照中认证的O-BOTH/O-MULTI原selected及风险归档。不得把O-COORD或C-MS当作OM16。

## 5. 公共计算图

沿用现有 `local_encode` 得 `e:[B,K,64]`、valid及两相rho。仅记录<cutoff的值参与计算；先mask后算，后续输入填NaN/随机大数不得影响输出。

条件编码：
- `h = condition_norm(ConditionBlocks(e + positional_encoding))`，保持原mask。
- `v = concat(masked_mean(h), last_valid(h))`，形状 `[B,128]`。
- `c = Linear(64,16)(GELU(Linear(128,64)(v)))`，形状 `[B,16]`。

未来参数：原 `Generator(16)`，独立于历史生成器；输出lambda_f>0及mu_f=tanh(raw_mu_f)。

未来：`s(n)=mu_f+exp(-lambda_f*(n-K)/1000)*(s_K-mu_f)`。

公共decoder：原 `Linear(16,64)-GELU-Linear(64,1,bias=False)`。

公共anchor：原 `Linear(32,32)-GELU-Linear(32,1)`，输入concat(s_K,c)。

公共输出：`y_hat(n)=anchor+decoder(s(n))-decoder(s_K)`。

**不向decoder额外提供时间、lambda、mu、c，不恢复旧pooled的194维readout。** 四臂的可用输出函数接口一致，不强制SOH单调，不命名潜变量为LLI/LAM。

## 6. 两种状态推断与容量控制

### 6.1 O：原状态递推，保持不动

`theta_h=G_h(c)`；`m_k=tanh(W_m e_k+b_m)`；`kappa_k=softplus(G_gain([e_k,c,rho_phase]))+1e-4`。

`g_k=-expm1(-kappa_k*mean(rho_phase)*.001)`。

初态零，每步先 `prior=Phi_h(state,.001)`，再 `state=prior+g_k*(m_k-prior)`。

历史与未来G_h/G_f是两套参数，各自从原相同数值初始化，不硬绑、不周期复制、不detach。

### 6.2 P：直接将相同历史token汇聚映射到同一r16状态

`state = tanh(Linear(40,16)(GELU(Linear(128,40)(v))))`。

它使用与条件通路相同的masked mean/last token，只替换最终状态构造。不是从未经跨记录编码的原始e直接均值，也不是回归16个真实物理状态。

P移除三个不参与计算的模块：G_h、measurement、gain；不保留闲置参数凑数量。未来G_f、条件网络、anchor、decoder全部保留。

### 6.3 容量为什么用40

原r16状态推断专用参数数：
- G_h: `(16*32+32)+(32*32+32)=1600`；
- measurement: `64*16+16=1040`；
- gain: `(82*32+32)+(32*16+16)=3184`；
- 合计5824。

P的128→40→16映射：`(128*40+40)+(40*16+16)=5816`，只少8个活跃参数。

**40是容量匹配选择，不是根据真实训练指标搜索出的宽度，也不代表物理维度。** M/A骨干沿用原d64/4头/FF88匹配方式；最终活跃参数总数运行前核对并锁定，不能为了精确相等加无用层。

这隔离的是整套状态估计模块相对常规池化映射的作用，不是其中某一个标量gate的独立因果作用。函数类与优化路径仍不同，参数接近不等于完全公平或同FLOPs。

## 7. 初始化、复用和实现边界

- 公共frontend/local/cycle_projection/condition_pool/G_f/anchor/decoder在同seed下使用原命名的独立初始化种子；同骨干的O/P公共权重初值逐项相等。
- P不得通过构造新模块改变后续公共模块的RNG序列。使用已有isolated_cpu_seed；新增projection使用固定新key，与目标域名称和臂结果无关。
- G_f的初值必须等同原Untied生成器的deepcopy结果；P可独立构建相同初值，不留无用G_h。
- OA16必须与当前 `StateDynamicsFlow(backbone='A',shared=False,r=16,seed=...)` 数值一致。不能改Attention的归一化、causal mask、激活或位置编码。
- 四臂未来端是同一个实现函数，不各自重写flow。
- OM16不微调、不重训。若旧权重缺失但相同合同风险归档可认证，复用归档，模型级可选检查记NA；不得自动扩成32次训练。
- 对源端复算中的跨环境数值差，保留原差异与原容差，不根据新结果放大阈值。以可认证原selected归档作为复用风险身份；确实无法配对则记录受限，不伪造结果。

## 8. 原BOTH多前缀目标完整保留

`L_total = F_100 + A_100 + .25*(F_K+A_K)`，K按成功更新前索引 `[40,60,80][update%3]`轮换。

所有未来损失使用相同实际query标签，短前缀不移动标签位置；未来相对时间为 `(actual_query-K)/1000`。

主/辅均独立前向；按原微批交错顺序处理dropout。future与anchor都用encoded MSE，分别按完整有效batch合法支持归一。NaN在减法前mask。aux anchor不合法时只该anchor项不监督，未来项保留；不删除电池。

**不得引入COORD、cross penalty、梯度手术、对比损失、时间一致性强约束、域路由或额外真实SOH输入。**

## 9. 训练合同与预算

- FP32；AdamW lr3e-4，weight_decay .01；有效batch32；clip1；原microbatch。
- 每条轨迹最多4000次成功更新；每100次完整source验证。
- update1500验证后重置patience，随后10次不改善停止；所有update100起候选均参与选模。
- 仅K100 source全程点加权native MAPE选checkpoint，不能看到target后改为别的权重。
- 24次新训练成功更新总上限96000。无需新增真实数据调试训练。
- 采用现有已授权GPU资源；不购买资源、不扩大账户权限。完整保存可恢复checkpoint、optimizer、RNG和训练履历，避免为归因再造巨量遥测。
- 正式运行完成后统一封存24个source选择，再评分新target；不在单fold完成后使用其target调整其它单元。
- 工程故障可以从同轨迹有效状态恢复，所有失败/重算成本保留；不以“重启新seed”删去不利轨迹。

## 10. 有限验收，完成后直接训练

全部是合成张量的前向、反向与身份测试，不调用optimizer：
1. OM16对原O-MULTI的参数/缓冲/计算图一致；K40/60/80/100输出与mask一致。
2. PM16/PA16的公共模块和对应O臂初值一致；state模块5816参数均在前向路径，梯度不以静态闲置参数填充。
3. OA16与旧C-AU构造同初始化、同forward；训练目标改为原MULTI而非旧SINGLE。
4. 同query恰等于cutoff时，预测等于学习anchor；任意已登记查询批次顺序不改变对应位置值。
5. cutoff后所有RAW/mask不可访问；只改未来槽不改变预测或参数梯度。
6. 训练标签只在loss中，forward签名不包含任何SOH或域信息。
7. 所有缺失/全缺失/部分支持输入数值有限，按共同策略处理；缺失的mask不被填成有效观测。
8. 原encoded/native尺度与BOTH微批分母一致；合成公式与已有MULTI loss输出及梯度一致。
9. 标准flow解析式及零跨度恒等成立；没有声称真实电池物理过程被证明。

禁止把验收扩展为零训练独立研究阶段。合成通过后连续执行所有24次正式训练、封存、评分、报告。

## 11. 对比、统计与适用范围

主比较（正值代表观测器更好）：
- D_M=R(PM16)-R(OM16)
- D_A=R(PA16)-R(OA16)

次比较：相同状态推断下M/A的差异。

结构交互：I=D_M-D_A。正I可能来自某个控制较弱；必须并列4臂绝对风险，不单独用I证明Mamba专属性。

主指标仍为逐电池后四域等权MAPE，native MAE/RMSE及电池等权完整保留。主比较两个97.5%域内配对电池bootstrap区间（10000次）用于名义95%的两项MAPE家族控制。先平均同电池两seed风险，不把seed当新电池；其它指标与交互95%为探索性。区间只条件于固定已曝光四域与现有训练。

source按原来源/context层级报告，不对191次重复出现构造独立电池区间。

全程、逐域、逐seed、逐电池胜率、near101–200/mid201–500/far501–1000/tail1001–5000和合法支持数全部报告。近远端比较用同电池交集；原337条主队列不因此缩减。全部四次删域仅描述，不授权实际删域或按域选模型。

实用性参考：相对MAPE下降至少2%、native MAE下降至少.0005、两个seed方向均正、至少3/4域主MAPE改善。该标准只区分强证据与有限平均信号，不抹去局部正结果。任何域同电池近/远MAE相对恶化>5%都单列绝对差与基数；不能用宏均值通过冒充所有时距安全。

## 12. 预先锁定解释与下一步边界

- OM16可靠超过PM16，OA16也超过PA16：支持观测器初始化通路的一般价值，不必以Mamba唯一性包装。
- 只在M条件成立：支持有限交互线索；需有源端和各域支持，不能只据一个大域平均。
- PM16达到或超过OM16：先前O与旧P的收益不能直接归因于观测器；保留更简单的预测器，停止复杂观测更新的自动扩展。
- M/A差异很小：骨干品牌不是主要贡献，不追加LSTM/Mamba3去找赢家。
- 新结构只有target好、source反向：报告为历史开发线索，不按target改部署选择或晋级机制。
- 任意结果都不恢复COORD，不组合fixedgain/r64，不加辅助权重搜索，不另起统计上更有利的目标划分。

本轮属于当前有效方法的必要结构对照。没有“无论结果如何必须提出新模型”的承诺，亦不把这组对照本身当新算法创新。

## 13. 交付内容

新分支保存：固定配置与运行清单；参数与初值匹配表；有限验收；24条训练履历及8条复用身份；source封存；32单元主结果；逐域/seed/电池/窗口表；两项主比较及交互；所有反例；简洁研究结论。

权重、RAW、单电池预测、标签、scaler及私人路径仍留授权私有位置，不上传凭证。代码、公开聚合、哈希和报告推送PCSA。复用旧工件不重写其科学结论。

最终报告必须直接回答：
1. 在完全相同未来Flow和监督下，观测器比普通初态映射多提供了什么？
2. 这一增量是否依赖跨记录Mamba？
3. 优势对应哪些域和时距，代价在哪里？
4. 哪些结论可以支持方法贡献，哪些仍只是工程结果？

完成上述任务即结束这一有界实验；不得自动开启第25次新训练。任务准备、实现验收和第一个seed完成均不是中间停止点。
