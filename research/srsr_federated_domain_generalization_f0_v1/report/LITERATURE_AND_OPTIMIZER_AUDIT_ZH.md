# FDG F0 文献、优化器与公平目标审查

日期为2026-11-13。本文件是执行前的方法与数值定义审查。没有新增神经训练，没有连接服务器，没有读取本轮目标标签或目标结果。

## 1. 审查结论与必须固定的实现条件

**22轮×20本地步×9客户端的方案可以与440步分层集中训练、9个各440步的本地模型匹配为3960个batch32梯度当量。匹配计算预算以后，三者的参数更新位置、更新次数和推理模型数仍须分别记录。**

| 条目 | 审查结果 | 执行前要求 | 置信度 |
|---|---|---|---|
| SCAFFOLD Option II | 端点差公式来自常学习率SGD更新的代数恒等式 | SGD，momentum=0，weight decay=0，不裁剪，不引入AdamW状态 | 高，原公式与推导直接支持 |
| 客户端权重 | 本轮选择source-train电池数权重 | 模型delta和SCAFFOLD control delta使用同一组固定权重 | 高，维持加权control恒等式所需 |
| 合法监督分母 | 客户端batch归一损失与旧pooled点归一损失一般不同 | 集中主对照按客户端完整batch32计算原BOTH损失，再按n/N聚合 | 高，下面给出反例 |
| E=20 | 是固定本地SGD步数 | 所有9客户端每轮均执行20次batch32更新，不解释为20个epoch | 高，预算恒等式 |
| 辅助前缀 | 20不能被3整除 | 各客户端以累计成功步连续轮换K40/60/80，不能每轮重置 | 高，避免改变辅助监督频率 |
| Local-only选模 | 9模型预测加权平均构成一个候选 | 同步时点共同选模，禁止逐客户端分别择优后拼接 | 高，保证单一明确预测器 |
| η和μ试跑 | 每outer fold仅使用该fold的source | 试跑权重弃用，正式从同一认证初始化重启，试跑与正式成本分开 | 高，隔离目标标签 |
| FedBN | 依赖BatchNorm本地化 | 先记录实际BatchNorm数量，无BN时作为文献比较，不新增退化训练臂 | 高，原机制依赖明确 |
| FedGaLA | 已有联邦域泛化与局部/全局梯度对齐研究 | 本轮不宣称首次FDG，不直接复用其target有标签线性评估 | 高，原论文与官方代码支持 |

这些条件固定以后可以进入有限工程验收。该审查未证明任何联邦策略能超过既有集中模型。

## 2. 原论文与官方代码核验

### 2.1 FedAvg

McMahan等在AISTATS 2017提出迭代本地SGD与服务器模型平均。数据量权重对应客户端样本数占比。本轮每个数据来源作为一个客户端，固定九客户端全部参与，属于cross-silo模拟。步数采样、SOH多前缀监督和选模由本任务登记。PMLR论文页没有给出可认证的原作者历史实现链接，本审查按论文算法定义复现。 [论文](http<PRIVATE_ABSOLUTE_PATH> [原文PDF](http<PRIVATE_ABSOLUTE_PATH>

### 2.2 FedProx

MLSys 2020原方法的本地子问题加入相对当前服务器模型的平方L2项。官方`PerturbedGradientDescent._apply_dense`使用梯度`grad + mu * (var - vstar)`，其中`vstar`由本轮服务器参数设置。F0因此登记下面的精确定义，所有可训练参数都纳入近端项。 [论文](http<PRIVATE_ABSOLUTE_PATH> [官方仓库](http<PRIVATE_ABSOLUTE_PATH> [官方优化器](http<PRIVATE_ABSOLUTE_PATH>

\[
\ell_{k,r}^{\mathrm{prox}}(w;B)
=\ell_k(w;B)+\frac{\mu}{2}\|w-w_r\|_2^2.
\]

每个客户端开始本轮前把`w_r`保存为独立常量。整个20步期间这个参考保持固定。近端项按参数元素求平方和，不能除以参数数量，不能每个microbatch重复增加四倍。有限差分或解析梯度验收应得到`mu*(w-w_r)`。

另一个官方项目FedBN的`train_prox`采用了平方和之后再开平方的实现。这个文件不能作为本轮FedProx近端项的来源。本轮直接采用FedProx原论文与其作者仓库的平方L2定义，避免跨项目同名实现差异。 [FedBN相关实现](http<PRIVATE_ABSOLUTE_PATH>

### 2.3 SCAFFOLD

ICML 2020 Algorithm 1与式(3)–(5)给出SGD梯度校正、两种control更新和服务器聚合。原文式(1)写等客户端权重，并说明可以扩展到加权情形。F0应登记完整参与、固定电池数权重的版本。此次检索尚未认证原作者2020官方代码仓库，以原论文为定义来源并通过代数QA核验。 [论文页](http<PRIVATE_ABSOLUTE_PATH> [算法原文](http<PRIVATE_ABSOLUTE_PATH>

以下推导用于审查F0实现。令`w_r`为服务器模型，`c_r`为服务器control，`c_k`为客户端持久control，`E=20`。客户端初始化`w_{k,0}=w_r`，执行

\[
w_{k,t+1}=w_{k,t}-\eta\{g_k(w_{k,t};B_{k,t})-c_k+c_r\}.
\]

固定本轮control与学习率，Option II为

\[
c_k^+=c_k-c_r+\frac{w_r-w_{k,E}}{E\eta}
=\frac1E\sum_{t=0}^{E-1}g_k(w_{k,t};B_{k,t}).
\]

右式由E次更新望远镜求和得到。若改成AdamW，端点位移包含自适应预条件、动量、偏差修正和weight decay，端点差除以`E*eta`不再等于平均原始梯度。引入裁剪或SGD动量也会改变该恒等式。自适应优化器版本需要独立算法身份、control定义和对照，本轮保持常学习率普通SGD。

固定权重`p_k=n_k/sum(n_j)`，采用

\[
w_{r+1}=w_r+\sum_kp_k(w_{k,E}-w_r),
\qquad
c_{r+1}=c_r+\sum_kp_k(c_k^+-c_k).
\]

初始化全部control为零，随后每轮应保持`c_r=sum_k p_k*c_k`。客户端的本地梯度本身不再乘`p_k`，防止重复加权。全局server学习率固定为1。断点恢复必须同时保存全局/所有客户端control、各客户端成功步计数、采样和dropout随机状态。仅恢复模型权重不能复现SCAFFOLD状态。

### 2.4 FedBN

ICLR 2021 FedBN把BatchNorm参数及统计保持为客户端本地状态，对其余参数执行平均。官方`communication`明确跳过名称含`bn`的项。它提供了特征分布异质性研究依据。原SR-Mamba使用LayerNorm与门控RMSNorm，执行时仍应通过`named_modules`输出BatchNorm实际数量。若为零，原FedBN操作会与FedAvg重合。 [论文](http<PRIVATE_ABSOLUTE_PATH> [官方仓库](http<PRIVATE_ABSOLUTE_PATH> [通信代码](http<PRIVATE_ABSOLUTE_PATH>

F0保留原网络，并在文献表注明这一适配边界。对全新目标来源如何得到目标BN状态也需要额外协议，本轮没有授权目标自适应。

### 2.5 FedGaLA

FedGaLA为AAAI 2025工作，预印本首发于2024年。它研究无监督联邦域泛化，通过客户端局部梯度对齐和服务器全局梯度对齐组织更新。官方实现支持SimCLR、MoCo等自监督视觉基座，不能把“联邦＋域泛化”或“两级梯度对齐”作为本项目原创点。 [原文](http<PRIVATE_ABSOLUTE_PATH> [官方仓库](http<PRIVATE_ABSOLUTE_PATH>

官方`utils.py::linear_evaluation`用目标域有标签子集训练线性分类器，再测试目标域。其评估信息预算与本轮零目标标签SOH预测有差别。未来若迁移其梯度思想，需要固定监督SOH损失、参数组、缺失mask与评价边界，不能整套套用官方线性评估并称为零目标监督。F0仅采用既有标准聚合，不追加FedGaLA结构。 [官方评估与聚合代码](http<PRIVATE_ABSOLUTE_PATH> [官方训练入口](http<PRIVATE_ABSOLUTE_PATH>

## 3. 客户端合法分母与pooled目标的区别

令客户端`k`的有效batch32中，主前缀未来query平方误差和为`Q_k`、对应合法监督数为`D_k^F`，anchor误差和及支持为`A_k,D_k^A`。辅助前缀有对应的`Q_k^K,D_k^{F,K},A_k^K,D_k^{A,K}`。本轮每客户端原BOTH损失写为

\[
\ell_k=\frac{Q_k}{\max(D_k^F,1)}
+\frac{A_k}{\max(D_k^A,1)}
+0.25\left\{\frac{Q_k^K}{\max(D_k^{F,K},1)}
+\frac{A_k^K}{\max(D_k^{A,K},1)}\right\}.
\]

这里每项的支持都必须来自原监督合同，不能随训练策略改写。若原实现的主/辅助future mask相同，可认证其分母相同后复用。原128个future query坐标继续固定，辅助前缀仅改变允许的输入截止点与对应anchor。未来mask仅用于源域监督分母，不能输入模型。

匹配集中对照的单步损失为

\[
\ell_{\mathrm{matched}}(w)=\sum_{k=1}^9p_k\ell_k(w;B_k).
\]

旧mixed-pooled的未来损失若为所有合法点直接求比值，则

\[
\ell_{\mathrm{pooled}}^F
=\frac{\sum_kQ_k}{\sum_kD_k^F}
=\sum_k\frac{D_k^F}{\sum_jD_j^F}\frac{Q_k}{D_k^F}.
\]

其隐含权重取决于当前batch各客户端合法点数，通常与固定`p_k`不同。主/辅助anchor支持又分别不同，因此单一电池数权重无法同时恢复所有pooled分母。

两客户端的简单反例中，固定电池权重均为0.5，合法点数为1和9，两个客户端的点均损失为1和9。客户端加权损失为5，pooled点均损失为8.2。两者即使使用相同模型、样本和优化器，也优化不同的数值目标。

此外，随机batch比值的期望一般不等于全客户端误差和与支持和的比值。F0最准确的目标定义为“固定电池数加权的客户端随机batch归一BOTH期望”。各策略使用同一客户端batch定义与分母，集中对照因此与其直接匹配。旧AdamW pooled结果作为历史上下文时，应披露优化器与目标的共同差异。

实现必须在每个客户端的完整batch32上先计算各项合法分母，然后将4个microbatch8的误差和除以该分母累积。跨客户端分母混合、每microbatch独立平均、按当前future长度改客户端权重，都会改变已登记目标。

## 4. F0有限可执行协议

### 4.1 固定身份

- Outer folds为UL_PUR、RWTH、ISU_ILCC，按预先的样本规模异质性选择。单seed为2024。
- 复用冻结576电池、原LODO source train/validation、原VIQ-only与合法标签支持。每fold九个source来源构成九客户端。
- 每fold分别计算固定source-train电池数`n_k`，所有5策略使用`p_k=n_k/N`。
- 同一认证未训练SR-111初始化，全部100525参数端到端训练。
- plain SGD，momentum=0，weight decay=0，无gradient clipping，无scheduler。所有策略使用该fold共同选定的常学习率。
- batch32采用客户端内有放回采样，microbatch8。较小客户端不跳过、不缩batch。重复抽到同一电池仍作为实际访问登记。
- `[40,60,80]`依每客户端累计成功更新数连续轮换，所有策略使用同一indexed采样/辅助前缀流。440步对应147、147、146次，顺序从40开始。
- common source scaler与参考视图处理沿用当前合同。训练前集中拟合的source统计要如实披露共享范围。

### 4.2 正式预算与选模

| 策略 | 每fold更新形式 | batch32梯度当量 | 模型优化步/通信轮 | 推理模型数 |
|---|---|---:|---|---:|
| CENTRAL | 每global step对9客户端各计算一个batch32，再按p聚合梯度 | 3960 | 440次global SGD | 1 |
| LOCAL | 9客户端各440步，各自保持原模型 | 3960 | 3960次client SGD，无聚合训练 | 9 |
| FEDAVG | 22轮，每轮9客户端各20步，然后加权模型平均 | 3960 | 3960次client SGD，22轮聚合 | 1 |
| FEDPROX | 相同22轮，加入已登记近端项 | 3960 | 3960次client SGD，22轮聚合 | 1 |
| SCAFFOLD | 相同22轮，持久control校正与加权聚合 | 3960 | 3960次client SGD，22轮聚合 | 1 |

各策略每fold访问126720个batch样本位置。主/辅助prefix各一次forward时，每样本位置包含两条prefix计算，实际forward数量另行记录。梯度当量相同没有保证耗时相同，SCAFFOLD通信control、9模型ensemble推理与central大有效聚合都增加不同成本。

每180当量进行统一source-validation native point-weighted MAPE评价。CENTRAL为20次global步，FL为1轮，LOCAL为所有客户端各20步。因此各正式策略均有22次选模检查点。source选模指标与训练的客户端加权MSE明确分别记录。复用原并列容差并选择较早checkpoint，update0是否入选应在锁中明确，建议沿用从头训练原规则仅评价实际更新后的候选。

LOCAL在每个同步时点用固定`p_k`组合九模型预测，然后对这一个ensemble统一选模。它需要完整9模型预测才能计算source全局指标。禁止以验证来源身份把电池路由到某个local模型，目标部署也使用同一ensemble规则。

### 4.3 Source-only有限pilot

所有pilot在各outer fold分别进行。禁止先跨三个fold平均验证结果再给三个fold选择一个η，因为另一fold的source可包含当前fold的目标来源。

1. 对每fold的`eta={0.001,0.003,0.01}`，分别执行CENTRAL与FEDAVG各360当量。CENTRAL为40个global步，FEDAVG为2轮。建议固定使用pilot末时点source MAPE，两策略算术均值最小者胜出，并列取较小η。这个建议需要写入执行锁。
2. η确定后，对`mu={0.01,0.1,1}`分别执行FEDPROX两轮，每项360当量。根据同fold末时点source MAPE选择μ，并列取较小μ。
3. 所有pilot权重与optimizer/control状态弃用，正式5策略回到同一认证初始化。不能继续pilot权重并少报更新。
4. 非有限试跑记录真实失败，按事前失败计分规则标为不可用。若一个fold全部登记η均无法正常执行，应报告该fold工程/优化阻塞，不追加未登记搜索。

| 成本类别 | 算式 | 总batch32梯度当量 |
|---|---|---:|
| LR pilot | 3fold×3η×2策略×360 | 6480 |
| μ pilot | 3fold×3μ×360 | 3240 |
| pilot合计 | 6480+3240 | 9720 |
| 正式合计 | 3fold×5策略×3960 | 59400 |
| 全部上限 | 9720+59400 | 69120 |

全部上限对应2211840个样本位置，其中正式1900800、pilot311040。失败尝试、重启浪费、验证及推理成本另计，不能从失败次数中删除。

两轮pilot只提供有限的早期稳定性和学习率选择依据。共同学习率有助于控制比较，但没有给每种聚合单独寻找最优η。F0结论应限定在登记的共同SGD训练条件下。

## 5. 有限数学与实现验收

正式训练前建议以下有限验收全部通过，使用合成数据与少量source固定样本，不进行额外架构搜索。

1. 同一参数、batch与随机状态，E=1的FedAvg加权模型更新与CENTRAL单步加权梯度更新一致。
2. μ=0的FedProx与FedAvg，在E=20、相同采样和dropout随机状态下逐轮一致。
3. SCAFFOLD第一轮zero control的客户端轨迹与FedAvg一致。Option II等于本轮20步原始梯度的平均。
4. 任意非均匀p下，聚合前后`c=sum p*c_k`成立。检查pointwise maxabs及相对误差，浮点容差预登记。
5. source合法分母完整batch32一次确定，与4microbatch累积的损失和梯度一致。全缺失项安全为零，合法项不得被NaN乘零污染。
6. 近端梯度恰为`mu*(w-w_round_start)`，没有microbatch重复系数、参数数归一或server reference漂移。
7. 断点恢复包含全部客户端模型/control/RNG/成功步/已用预算与候选选模状态，恢复后下一批及更新结果一致。
8. source/target访问守卫封存全部15个正式source选择及pilot身份后，才允许统一target评分。source标签仅监督，不进入模型前向。
9. 实际BatchNorm数量、参数总数、scaler SHA、数据SHA、初始化SHA、source选模支持与输入前缀隔离认证齐全。
10. 日志同时保存global SGD步、client SGD步、server轮、batch32梯度当量、样本位置、aux分布、通信量及耗时，不混用这些单位。

## 6. 优势、风险与可写结论

### 优势

- matched CENTRAL直接共享客户端损失和采样定义，可以区分聚合/局部更新影响与训练目标改变。
- plain SGD与SCAFFOLD原Option II操作一致，control代数可以逐轮检查。
- 相同计算当量、固定source选模与完整失败记录，使不同策略的可行性比较具有明确身份。
- 单fold独立source选η/μ，能够避免跨fold调参时把本fold目标来源间接纳入选择。

### 风险与适用范围

- 三fold单seed只支持F0可行性判断。不同fold source上下文重叠，不能把其电池或梯度测量当独立重复。
- E20与共同短pilotη是限定配置。失败或负结果仅约束该登记配置，不能推论所有联邦优化或SRSR不适合FDG。
- 原historical AdamW pooled与本轮matched SGD的目标、优化器和更新位置同时变化，二者差异须保留这种归因限制。
- 全参与9source客户端与无网络故障的模拟环境尚未检验部分参与、通信延迟、异步、掉线或客户端新加入。
- 统一source预处理与统一source验证表明存在集中协调。没有DP或安全聚合的实现及攻击评估时，隐私主张仅限数据分区训练流程的描述。
- LOCAL需要九模型推理，不能只按单模型参数报告部署成本。
- 已有目标来源历史研发曝光，不能把本轮称为独立未见研发盲测。

F0可以回答登记策略是否正常收敛、相对matched CENTRAL的source/目标风险、负向来源、近远端代价、聚合漂移及计算通信成本。若有稳定有利方向，再提出针对已观察问题的下一阶段机制。预测改善、SRSR内部机制与联邦优化贡献需要各自对应对照。

**本轮没有可报告的训练效果。该审查支持在固定上述计算身份后执行有限F0，结果是否支持继续研究由真实source封存及统一目标评分决定。**

