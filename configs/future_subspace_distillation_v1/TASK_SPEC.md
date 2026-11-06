# PCSA：未来轨迹可观测子空间蒸馏 FSD-Flow V1

日期：2026-11-06。候选研究名称：Future-Subspace Distillation for Prefix-to-Future Flow。这是新方法假设，不是已验证创新、物理状态辨识或论文录用承诺。

## 0. 执行授权、基点和明确预算

从 `fallenplum/PCSA` 提交 `da1f2c562e1fe63c34553ed738442789eef56194` 建立独立分支 `codex/future-subspace-distillation-v1`。

本任务授权**连续完成教师拟合、有限验收、24次新学生训练、源选模封存、统一目标评分和最终机制报告**。不得只交付文献评审、教师缓存或“下一轮建议”。不执行旧META-MIX补种子，不恢复CT、PG、META、EPO、Carry、QSR、观测器、硬共享、COORD、BAL。

- 4个外层LODO折，每折建立一个独立source-only教师。
- 每折教师先做一次内部遮点诊断拟合，再做一次全source-train合法标签拟合；合计 **8次统计拟合，每次100个EM迭代，上限800个EM迭代**。没有神经教师优化器训练，也不把统计拟合算成0成本。
- 学生3臂 × 4折 × 2种子 = **24次新增神经训练**。每次最多4000个成功AdamW更新，合计上限96000。
- 复用Linux PM16和Attention–Query各8个对应单元。主评价最多40个神经预测器单元；教师重建诊断绝不加入部署排行榜。
- 不追加第三个种子、第二个教师秩、第二个蒸馏权重或另一个骨干。完整新矩阵不因中途得分不好而取消。工程错误修复后以同一身份恢复；无法修复则如实报告。
- 只有第7节规定的权限/数值/数学退化例外可停止或跳过对应单元，不以“尚未达到晋级阈值”作为暂停本轮的理由。

## 1. 固定问题与信息边界

部署只输入最早100条provided records的合法VIQ与point_mask。不得输入实测SOH100、历史SOH、温度、材料、规定倍率、协议名、dataset ID、真实未来长度或未来label mask。这里的记录坐标不冒称经过认证的物理循环。

四目标仍为HUST、RWTH、ISU_ILCC、MATR。每折source仍为其他九个来源，并保留原source train/val电池身份；任何target电池均不得进入该折教师。不得为了增加教师样本跨外折共享教师或先在全部十来源拟合一次。

继承原train-only scaler、合法loss/score mask、encoded/native转换、128个101–5000整数query及dense插值评分。SOH仅作为原有source训练监督、教师训练目标和评分标签。

教师只使用 `target_encoded[:, query_records-1]` 与对应原 `loss_mask`。不增加dense标签监督、不读取未来VIQ、不人为补齐尾部、不归一化到真实寿命、不将EOL作为输入。缺失标签不是0。训练已有BOTH的K40/60/80 anchor监督仍保留，但不额外送入教师。

上游静态容量阈值可能影响phase mask的既有限制继续披露。新方法没有额外输入元数据，不等于重新证明整个既有加工链完全与元数据无关。

## 2. 具体问题、近邻方法与候选差异

已有PM16让历史summary通过最终预测误差间接学习。新假设是：**把source训练未来曲线概括成低维预测代码，并只在该电池实际未来观测支持的方向监督历史代码，可以比不使用这种监督、或按整向量等方差模仿更有效。**

本轮明确区分两种问题：
1. 给定一条部分可见未来SOH曲线，哪些潜在方向受到标签约束？——本轮教师的信息矩阵处理这个问题。
2. 这些方向能否从前100条VIQ预测？——必须由学生泛化结果检验，不能由教师重建好来替代。

最近邻：
- Karlsson等，AISTATS 2022，Using time-series privileged information for provably efficient learning of prediction models；§2–3讨论训练期中间时间序列与高斯线性系统的样本效率，不可把其假设直接套到电池，也不能声称使用未来信息首次提出。 https://proceedings.mlr.press/v151/k-a-karlsson22a.html ; https://arxiv.org/html/2110.14993v2
- TimeKD，ICDE 2025；§IV-B/D，以未来ground-truth prompt构造教师，再做特征与关系蒸馏。本任务不引入LLM或文本提示；不同点是每个电池不同未来支持下的可观测方向。 https://arxiv.org/html/2505.02138v1
- LatentTSF，ICML 2026；§3.3–3.5，冻结点级autoencoder并预测未来潜在序列；不能把“在latent空间监督”当首次。本任务保留原SOH预测目标，使用曲线级8维教师，不复制其高维逐点状态。 https://proceedings.mlr.press/v306/yang26y.html ; https://arxiv.org/html/2602.00297v1
- Probabilistic Conformal Distillation，NeurIPS 2024；§3.2，讨论信息不对称下强制点对齐的限制；其多模态分布、正负样本与几何关系目标并非本任务实现。 https://proceedings.neurips.cc/paper_files/paper/2024/file/3fb97beb678a1c46bf25f40b3a8c6f98-Paper-Conference.pdf
- Tipping与Bishop，1999，PPCA；线性高斯潜变量、EM与后验本身是经典方法，不是本任务的数学原创。 https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ppca-jrss.pdf

候选贡献边界：source-only部分曲线教师、按观测信息支持的方向蒸馏、学生代码实际参与既有Flow参数生成。三者是否形成有价值的新组合，要以同容量与同trace控制的独立收益和进一步近邻审查为准。不得写“首次”“恢复真实电化学状态”或“具有普适泛化保证”。

## 3. 教师：明确的低秩统计模型，不训练大网络

### 3.1 教师定义

Q=128，teacher秩r_T=8。对电池i的合法未来query集合O_i：

`Y_i[O_i] = m[O_i] + B[O_i,:] z_i + epsilon_i`；
`z_i ~ N(0,I_8)`，`epsilon_i ~ N(0,sigma2 I)`。

m为各query的source训练可见均值，固定不在EM中更新；B为128×8基矩阵；sigma2为工作模型残差方差。三个量全部来自该折source-train。单个teacher秩8是预登记容量，不是电池恰有8种机理。

无任何source-train观测的query行设m=0、B=0并标记ineligible；该query不能成为教师伪标签或评分中的真值，原学生评分范围不因此改变。

### 3.2 精确的条件后验与信息支持

对冻结教师，令 `G_i = B_O^T B_O / sigma2`：

`Sigma_i = (I + G_i)^(-1)`；
`z_teacher_i = Sigma_i B_O^T (Y_i[O]-m[O]) / sigma2`；
`C_i = I - Sigma_i`。

计算均采用FP64的对称求解/eigendecomposition。C是“单位先验下后验方差减少量”，不是经过校准的真实电池置信度，也不是早期VIQ可预测性的概率。

无合法未来监督时z_teacher=0、Sigma=I、C=0；该样本保留在原任务中，只是不贡献蒸馏loss。不能填未来标签制造teacher code。

C的特征值为g/(1+g)，在[0,1)；B_O v=0时Cv=0。这是本轮拟检验的支持感知：未来标签不能区分的方向，不被当成确定的坐标目标强制拟合。

### 3.3 每折固定两次拟合，所有学生共用同一个教师

第一遍为source-only遮点诊断：每个至少5个合法query的source-train电池，按固定ID/query哈希保留首末合法query，从内部位置遮去floor(0.2*n_i)个，至少1个，仍保留至少2个输入点。仅剩余点进入m/B/sigma拟合；100次EM后，以剩余点计算posterior并在遮掉的点重建。对比该teacher的m-only重建和同一可用点上的线性插值；不支持插值的点标NA，不外推造真值。这个诊断是曲线补全，不是早期VIQ预测，不进入主榜。

第二遍用全部原source-train合法query，重新初始化并固定100次EM，冻结最终教师供学生训练。诊断结果不用于选择秩、噪声floor、迭代数或超参数。教师不可在source-validation上拟合；不读取target。两次拟合都保留记录。

固定实现：参考包 `MaskedFactorTeacher.fit`；seed20261106，初始化每元素标准差为0.1*sqrt(max(observed residual variance,noise_floor)/8)；sigma2初值为max(0.5*variance,noise_floor)；noise_floor=1e-4（encoded SOH平方单位）；每query M-step仅用该query原本可见电池；求解ridge=1e-8。这个floor不是声称真实测量噪声为某个值。

100次后SVD固定正交坐标规范：奇异值降序，各列最大绝对值元素取正；不按source/target预测效果旋转或选择模式。基础模型仍只是固定均值的masked PPCA近似，不声称标准PPCA所有最优性结论适用。

最后按每个source-train电池ID缓存z_teacher、Sigma、C、支持数及teacher身份。K40/60/80/100使用同一未来轨迹代码目标；学生始终按各自K重新编码，不让K后VIQ进入短前缀学生。

## 4. 学生网络：教师代码只作监督，预测代码真正进入Flow

从认证未训练PM16构造，不从selected微调。不加载CT区域分支。

原history summary `h:[B,128]` 来自现有local前端、跨记录Mamba、mean+last。新增：

`z_hat = Linear(32,8)(GELU(Linear(128,32)(h)))`；
`h_plus = h + Linear_no_bias(8,128)(z_hat)`。

融合8→128权重初始化为0；代码MLP采用同seed私有初始化key `pcsa_fsd_future_code_bridge_v1`。新增模块不增加Dropout，避免额外随机调用干扰旧模块公共RNG。

之后所有既有 `condition_pool`、`state_projection`、`generator_f`、`anchor_head`均读取h_plus；原r16 Flow、decoder和query不变：

`s(n) = mu + exp(-lambda*(n-K)/1000)*(s_K-mu)`；
`y_hat(n) = a_hat_K + D(s(n)) - D(s_K)`。

输出代码8维与未来Flow状态16维是不同对象，不直接强行相等。z_hat不是SOH，也不命名为LLI/LAM/温度/协议。它只是尝试预测训练曲线教师的代码。

**绝对禁止**把z_teacher、Sigma、C、future mask、future_length传入student forward。训练期也必须用z_hat做融合，不能teacher forcing把真实未来代码输入Flow后再声称纯前缀。缓存只能被loss读取。

新增参数：128→32为4128，32→8为264，8→128无bias为1024，合计5416。三臂均应为100525+5416=105941个活跃参数。无永久闲置权重。零融合首步允许code参数不受主任务梯度，但蒸馏臂有其监督梯度；后续CAP也应通过非零融合得到主任务梯度，记录这一动态。

### 实现入口

新增独立模块目录 `scripts/future_subspace_distillation/`。参照 `PooledStateDynamicsFlow.infer`，在128维summary形成之后插入桥接层。不得恢复旧observer的generator_h/measurement/gain。teacher不应成为student子模块或进入部署state_dict。保存Student.predict所需权重时不依赖teacher文件即可预测。

## 5. 三个同容量训练臂

### FSD-CAP：没有教师监督的容量控制

同一个code+fusion网络，只有原BOTH损失；代码可以通过主预测被学习。本臂不是简单旧PM16，它控制新增5416参数的收益/代价。

### FSD-ISO：按样本可信度等方差模仿

`e_iK = z_hat_iK - stopgrad(z_teacher_i)`，`cbar_i=tr(C_i)/8`：

`ell_ISO(i,K) = cbar_i * ||e_iK||^2 / 8`。

它是常规坐标模仿配合样本级权重的控制，**不是TimeKD或PCD完整复现**。

### FSD-SUB：按观测支持方向监督

`ell_SUB(i,K) = e_iK^T stopgrad(C_i) e_iK / 8`。

二者每个电池的二次权重矩阵trace相同，但并不保证损失值、梯度范数或训练轨迹相同。主比较SUB对ISO用于区分方向支持与只调样本强度；不能声称精确等梯度控制。

### 公共总损失

原BOTH不改：`L_base = L_F100 + L_A100 + .25*(L_FK + L_AK)`。

ISO/SUB：`L_total = L_base + .01 * (mean_batch ell(100) + .25*mean_batch ell(K))`。

CAP：`L_total=L_base`。

gamma=.01、r_T=8、fusion位置、sigma2 floor均为登记工程选择，不是理论常数。不进行grid search。teacher缺失样本的蒸馏项为0，但分母仍是实际完整effective batch大小；不能按microbatch各自平均或按“有teacher”的样本数改变对照权重。原主任务mask与分母完全不变。

只对student反传，teacher产品全部detach。原短前缀aux独立随机前向和K轮换保持原顺序；无需第二套独立神经teacher前向。

## 6. 理论依据与必须保留的限制

### 6.1 在工作模型中是精确结论

- Gaussian后验公式按实际合法观测子集计算，而不是零填充PCA。
- C=G(I+G)^(-1)半正定；B_O v=0则Cv=0，所以不惩罚该模型下不可观测的方向。
- 给定同一B与sigma，增加合法观测使后验协方差在Loewner序下降；不能由此推出实际学生误差下降。
- 若B'=BR且R正交，z'=R^Tz、C'=R^TCR，则二次损失不变。仅为正交重参数化性质，不是任意非线性坐标不变性。
- r=8是压缩选择；高斯、低秩、同方差、固定参数都只是工作假设。

### 6.2 不能从教师重建推出前缀可预测

普通未加权坐标回归的总体最优解是E[z_teacher|X_prefix]；其误差存在条件方差项。这不要求student复制每个电池只有看未来才知道的随机成分。

对本轮加权目标，最优条件方程是：
`E[C | X] z*(X) = E[C z_teacher | X]`（ISO把C换成cbar*I）。
不能在C依赖未来支持时，仍无条件宣称最优解就是未加权条件均值。标签支持可能与寿命/停止测量有关；本方法不解决非随机缺失偏差。

本轮只抑制教师自身没有观测支持的坐标监督，不证明剩余坐标都可由100条VIQ恢复。posterior covariance不计字典估计不确定性、模型失配或未知来源偏移；不可用它给出部署概率区间。

### 6.3 不可包装为新的数据或已成立的物理机制

教师仅重新组织已有合法source标签，没有新增观测信息。真实收益可能是低秩监督或正则化，不一定是更真实的健康状态。若教师为固定线性结构，部分损失与结构化目标投影有密切关系；不得把标准因子分析、常规蒸馏本身重新命名为新理论。

这也不是恢复PG：PG使用student自身输出Jacobian限制预测修正；这里没有student Jacobian/隐式优化层，监督目标和方向来自真实source训练标签及其支持。

## 7. P0有限验收与训练前作用量检查

必须先跑，完成后自动进入正式学生训练，不单独停在准备阶段。

### 7.1 纯数学/合成验收

参考包有15项CPU测试，属于参考模块合成检查，不是PCSA集成结果。Codex补齐仓库GPU接口测试：
- NaN/巨值在缺失标签、不可见VIQ中不得影响合法输出；合法观测非有限必须失败。
- teacher posterior同直接线性求解一致、C半正定/上界I、无观测C=0、零空间不受SUB监督、正交坐标变换一致。
- ISO/SUB每样本trace相同；有效batch分母和microbatch梯度累加一致；teacher无梯度。
- 三个新学生同seed公共初值与新桥接初值一致；105941参数；零fusion恢复原未训练PM16。
- K40/60/80/100不可见前缀隔离；n=K锚定；query置换与分批一致。
- 导出的student移除teacher缓存仍能预测；forward仅允许raw/point_mask/query/K等原合法参数。

### 7.2 source-only教师作用量，训练前就要报告

每折给出：内部遮点重建相对均值/插值、source训练重建、teacher代码协方差谱、C特征值分位数/trace/effective rank、每样本C与cbarI的相对Frobenius距离、n=0比例、各实际未来支持长度分布。不得只看一张低维可视化。

“先验方差减少”与“早期VIQ可预测”分开报告。teacher reconstruction难以优于均值时记为弱教师，不能在报告里吹嘘其语义；不据此擅自换神经teacher、增加rank、调noise或读取target。

### 7.3 唯一允许的科学退化例外

正常计划是24次全部完成。若某折训练集全部没有合法teacher标签，或teacher严格数值退化为零basis/全部C=0，ISO和SUB没有定义可用监督，停止该折teacher臂并记录，而非盲跑。CAP仍按该折原数据训练。

若某折**所有**具有teacher监督的样本都满足 `||C-cbarI||_F/max(||C||_F,1e-12)<1e-6`，则SUB与ISO已在登记数值尺度退化为同一个目标。该折只执行CAP和ISO，SUB标 `NOT_INDEPENDENT_CONTRAST`，不复制成绩冒充新训练，也不调参强行制造差异。此例外只因函数不可区分，不是因预测效果不理想。事前保存证据；正常预算仍24上限。

不可用数据身份、非有限数值、teacher触碰target或信息泄漏属于工程阻断，应修复到固定合同后恢复；没有更改模型/预算权限。不得为了达到相同初值哈希强行改算法。

## 8. 正式训练矩阵与可复用工件

每臂FSD-CAP/FSD-ISO/FSD-SUB × HUST/RWTH/ISU_ILCC/MATR × seed3407/2024，具体24单元见JSON。

全新训练从PM16认证未训练归档开始；不加载旧selected作为新方法初值。新桥接构造放在独立CPU RNG上下文，不消耗正式训练随机流。三臂共享同seed桥接初值，同一个教师被两种子三臂共用。

公共设置继承 `scripts/mamba_flow_fair_confirmation/train.py` 的B0-FAIR及既有BOTH循环：AdamW lr3e-4、wd.01、betas(.9,.999)、eps1e-8，FP32，有效batch32、microbatch8，clip1，最大4000次成功更新，每100步验证，1500步前不消耗patience，随后连续10次无改善早停，source指标仍原K100完整轨迹native点权MAPE。无scheduler，无新源风险加权。

统一Linux/A6000环境类，记录Python/Torch/CUDA/cuDNN/driver/TF32/SDPA等实际配置；每卡最多一个本轮worker，避免重复平台混杂。合法重载数值容差新模型以事前FP32接口验收为准（建议atol2e-6、rtol1e-6，原旧结果认证保持原记录），不得根据target分数改变。保存被修复事件，不能把FP32容差核验表述成逐位恢复。

旧对照：PM16来自 `results/common_flow_linux_confirmation_v1`，A-Q来自 `results/backbone_flow_factorial_closure_v1`；身份沿冻结fit/selected/scaler/score记录认证。旧工件缺失标NA，不未经授权补训。三个FSD模型与PM16相比多5416参数，只有三臂之间是精确同容量；A-Q是竞争参考不是机制消融。

## 9. 教师与模型选择必须隔离

1. 先冻结source教师和三臂模型合同。
2. 24个学生均只使用source训练和source验证选模。教师从不在验证电池上拟合。
3. 全部学生source选择封存后才统一评分target。
4. source-validation未来标签可以在选模封存后仅用于教师代码诊断。student预测与teacher诊断分开函数/缓存，不能用oracle code替代部署预测来选模。
5. target上不计算teacher codes、不使用target未来mask指导forward、不做教师重建排行。target标签仅进入既有评分器。

## 10. 统一输出与机制诊断，不新增训练

### 10.1 风险

唯一主要比较：`R(FSD-ISO)-R(FSD-SUB)`，正值有利SUB。
关键次比较：SUB对CAP、SUB对原PM16；ISO对CAP；SUB对A-Q。报告全部风险，不只主差值。

同电池两种子风险先平均，随后域内电池等权、四域等权。主MAPE、native MAE/RMSE、电池等权、每seed、每域、全部近/中/远/尾窗口以及288块近远同电池交集保留。四次删域仅描述，不创建新主队列。未来轨迹missing mask不因教师改变。

唯一主比较使用95%固定域内配对电池bootstrap10000次，seed20261106。其余为探索性95%。区间条件于已拟合种子与已曝光四域；不把191次source context出现当191个独立电池，也不宣称新域或完整训练随机性覆盖。

### 10.2 源代码学习诊断

封存source选模后，在source-validation合法未来上计算冻结教师的诊断code，报告student z_hat对teacher posterior mean的ISO/SUB误差（K40/60/80/100），与teacher prior-mean=0控制比较。不能拿teacher重建好直接当student预测好。

记录新code路径的梯度、融合改变/原summary范数比、未来loss与KD loss及其作用量。固定selected将fusion输出置零，比较source预测变化；此干预不是重新训练CAP，不能替代训练对照。初始零融合不代表训练结束也为零。

报告标签支持长短与C的关系，避免方法只是按样本有效长度重新分配监督却被说成动力学辨识；支持长度是事后诊断分层，不输入模型也不据此选模型。

对source-val曲线做固定后验遮点诊断，检查C实际各向异性及低支持方向的监督减弱；不追加学生训练。不要预设可视化应该出现退化阶段分簇。

### 10.3 结果解释

- SUB只优于PM16却不优于CAP：不能证明未来teacher监督有独立作用。
- ISO优于CAP、SUB不优于ISO：支持普通未来标签表示监督，不支持方向性支持机制。
- SUB优于ISO但不如PM16：支持相对机制，但整体方法不值得替换工作基座。
- SUB超过CAP、ISO、PM16，且种子和来源方向合理：支持进一步研究本具体支持感知蒸馏，不等于Mamba不可替代、真实物理状态或论文级原创性已经成立。
- teacher重建好而student code预测差：未来轨迹结构与早期可预测性之间仍有差距，不能把教师当成“理论上学生也该做到”的上界。
- 分支未使用或SUB≈ISO：明确报告机制未激活，不根据target更换teacher秩或噪声。

预先说明投入参考（不用于中途截断24次）：相对PM16目标宏MAPE改善≥2%、nativeMAE下降≥0.0005；主SUB−ISO差值方向在两个seed均有利；至少3/4域均值方向合理；同电池近远端>5%代价单列，不用均值抹去；source方向与target分开报告。参考不是录用标准，也不将未过幅度阈值的真实正向效应归零。

## 11. 交付文件

新增 `scripts/future_subspace_distillation/` 中的teacher、model、losses、train、evaluate与测试；配置和执行锁；每折pilot/final teacher拟合账目及诊断；24fit/16reuse清单；PRIMARY_RESULTS、PER_SEED、PER_DOMAIN、NEAR_FAR_SAME_CELL、TEACHER_SUPPORT_SPECTRUM、TEACHER_MASKED_COMPLETION、STUDENT_CODE_PREDICTABILITY、FUSION_INTERVENTION、COMPUTE_LEDGER、FINAL_EVIDENCE_REVIEW。

教师参数、每电池code/C、预测、标签、mask和checkpoint留在授权私有目录；公开仓库只发布可共享实现、聚合结果和脱敏身份。不要在公开JSON输出有凭据的raw链接或数据。

结束时必须分别回答：teacher支持机制是否成立；未来代码是否能从早期VIQ预测；三臂与PM16实际性能；新代码是否进入预测路径；主要剩余来源/时距代价；是否值得作为后续方法候选。不得只输出一个晋级状态。

## 12. 本地参考包状态

`future_state_reference.py`提供masked EM、posterior、C、三臂公用student桥接与ISO/SUB损失的可运行参考。`test_future_state_reference.py`有15项CPU合成检查，已运行通过；没有访问PCSA私有数据、没有正式训练和GPU集成验证。它不是完成的PCSA训练器，Codex必须按固定接口接入后再执行本任务。

所有参数/数据/训练核对完成后，直接进入本预算内新学生训练；不要让用户再提供“是否继续”的授权。实际工程不可执行时如实给出具体阻断，不伪造试验结果。
