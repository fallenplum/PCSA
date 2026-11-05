# PCSA：预测几何联动 Flow——完整执行任务书 V1

日期：2026-11-05  
仓库：`fallenplum/PCSA`  
固定基点：`a60ce95f3e49e1cc385d6e395418f4d02977bd60`  
新分支：`codex/predictive-geometry-flow-v1`  
状态：**新提出、尚未在PCSA数据上训练的候选实验。**

## 0. 本文件解决上份附件的执行缺口

上份 `PCSA_BACKBONE_FLOW_CLOSURE_RESEARCH_DECISION_20261105.md` 是阶段评审，第8节明确不授权新训练。它不能充当下一轮实验任务书。本文件是新的、有明确模型与预算的训练任务，取代上份评审对“下一步执行范围”的零训练限定；旧报告和旧实验结论不改写。

**授权且要求完成：3个新模型 × 4个固定LODO任务 × 2个种子，共24次新训练，成功更新总上限96,000。另复用16个旧单元，形成40个评价单元。**

有限实现验收后连续完成全部24个训练单元、source选模封存、统一目标评价和最终报告。不停在文献、敏感度诊断、模型实现或第一个种子阶段；不因“未给范围”再次询问用户。不得因中间分数不理想而自行取消剩余单元，也不得增加未登记模型。真实数据或算力不可用时必须准确报告阻断项，不能伪造完成。

## 1. 本轮究竟要回答什么

已知：当前Mamba–Flow相对登记Query头有范围受限的平均收益；骨干×预测头在已曝光目标域出现排序交叉。但尚未证明参数敏感度是主要错误原因，也未证明Mamba具有不可替代的物理机制。

**本轮假设：在历史表示生成初始状态和未来动力学参数时，使一个可学习的参数修正受“这些修正会如何改变未来SOH输出”的局部度量约束，能否比同容量的普通修正获得更可靠的预测？**

目标是直接检验一个新网络层，而非继续测量导数后只写报告。工作名为 **PG-Flow（Predictive-Geometry-Coupled Flow）**。此名称不代表已经确认原创性或有效性。

主比较：PG-GEOM对同范数控制PG-ISO；同时必须比较PG-RAW和原PM16。只比原基线好、不超过同容量控制，不支持几何方向机制。

## 2. 固定任务与已有基座

- 部署输入：单电池前100条提供记录的VIQ与合法point mask；形状`[B,100,2,150,3]`。不输入实测SOH、SOH100、温度、材料、协议、倍率、来源ID、其他目标电池或未来轨迹长度。
- 上游静态容量阈值影响mask的历史限制照实披露，不声称另行证明整个加工链无元数据。
- 四个固定目标：HUST、RWTH、ISU_ILCC、MATR。每折其余九来源为source池。原提供ID、划分、source-train scaler与合法标签支持不变。
- 查询：继承128个101–5000整数位置；dense重建与native评分完全沿用。坐标称provided records，不冒称已认证的物理循环。
- 训练K100主任务，独立K40/60/80辅助前向按原顺序轮换；辅助权重0.25。
- 保留原BOTH、原点权encoded MSE、原source K100点加权native MAPE选模；不使用BAL或COORD。
- 原M-F/PM16为工作基线；A-Q为必要竞争参考。二者复用已固定的双种子selected，不选每域较优平台或种子。
- 四目标已曝光，是开发验证，不是新增盲测。

## 3. 网络的唯一新增位置

复用PM16原局部前端、跨记录Mamba、池化、状态投影、条件编码、参数生成器、学习起点和Flow读出。

原编码器给出`h=[mean(x),last(x)]`，形状`[B,128]`。保持：

- `c = condition_pool(h)`，`[B,16]`；
- `u_s = state_projection(h)`，`[B,16]`；`s0=tanh(u_s)`；
- `r_raw,u_mu = generator_f.net(c).chunk(2,-1)`；
- `lambda0=softplus(r_raw)+1e-4`；`mu0=tanh(u_mu)`；
- `a0=anchor_head([s0,c])`，`[B]`。

必须直接获取tanh之前的量，不能通过`atanh(clamp(s))`反推。generator只调用一次，避免不必要的重复与随机序列差异。

**新增修正网络：`128 → 32 → 48`，GELU，两个Linear均有bias，无新dropout。参数数为5,712；三个新臂总参数均为106,237。**

令`u=R_phi(h)`，有界修正建议为：

`v = 0.25 * u / sqrt(1 + sum(u**2))`。

因此每个样本的`||v||_2 < 0.25`。48维依次对应16维初态pre-tanh、16维平衡态pre-tanh、16维对数速率的局部修正。半径0.25是固定工程超参数，不是物理理论给定值。

三个新臂的修正网络同seed逐位同初始化：首层用登记种子构造，末层weight与bias全部置零。公共模块从认证的原PM16未训练归档恢复，严禁selected微调。零修正时新模型在数值容差内复现原未训练PM16函数。首步末层获得梯度，首层初始梯度为零是零末层初始化的正常结果；非零修正后再验全路径。

新增层放在原参数产生之后、未来Flow之前，不读取真实标签。不增加历史观测器，不恢复任何硬共享假设。

## 4. 输出度量与显式公式

对同一电池定义局部坐标`q=(u_s,u_mu,log(lambda0))`，维度48。固定本次修正的原学习起点`a0`，预测残差为：

`F(q,tau) = D(mu + exp(-lambda*tau)*(s-mu)) - D(s)`。

这里`D`沿原`Linear(16,64) → GELU(exact) → Linear(64,1,bias=False)`。

设`e=exp(-lambda*tau)`、`z=e*s+(1-e)*mu`，`d_z=grad D(z)`、`d_s=grad D(s)`。原始局部坐标的三段导数：

1. `J_s = (d_z*e - d_s)*(1-s*s)`；
2. `J_mu = d_z*(1-e)*(1-mu*mu)`；
3. `J_loglambda = -d_z*tau*lambda*e*(s-mu)`。

这里显式包括`-D(s)`的导数，不能漏掉。Jacobian对的是**保持a0不变的候选修正坐标**，不是raw VIQ→SOH的完整网络导数。a0对历史特征和base状态的原梯度仍正常回传。

### 4.1 固定几何查询，避免请求依赖和未来支持泄漏

从原128个query取索引`round(linspace(0,127,16))`，共16个固定位置。每个cutoff的时间为`(record-K)/1000`。所有16点均参与几何计算，不访问未来loss_mask/score_mask、寿命、标签或目标错误，不根据实际请求query子集改变度量。

将每行导数乘`0.2/sqrt(16)`得到native residual RMS意义的`J`，形状`[B,16,48]`。

`Jbar = J / sqrt(||J||_F^2 + 1e-12)`。

该归一化保持方向信息，但不等于真实测量噪声归一化。全局标量权重固定`beta=4`。16个探测点覆盖登记范围，不保证它是某块电池实际未来可评分范围。

### 4.2 几何修正层

给定当前网络得到的Jbar和可学习建议v，解：

`delta_G = argmin_delta 0.5*||delta-v||^2 + (4/2)*||Jbar*delta||^2`。

闭式解：

`delta_G = (I + 4*Jbar.T*Jbar)^(-1)*v`。

不要显式求逆。使用Woodbury：

`delta_G = v - 4*Jbar.T*solve(I_16 + 4*Jbar*Jbar.T, Jbar*v)`。

Cholesky因子与Jbar对反向使用stop-gradient，每次前向按当前参数重新计算。反向仍经过v、求解的线性映射、修正后的参数和最终Flow；不构造神经网络二阶导数。**因此该梯度是冻结局部度量的近似训练规则，不是对完整J依赖精确隐式微分，也不等于自然梯度优化器。**

GELU输入导数用解析表达：`Phi(x)+x*phi(x)`。无需对整个编码器反向16次，也无需读取未来标签。不得更换GELU近似或半精度。

## 5. 三个同容量新模型

|臂|实际修正|用途|
|---|---|---|
|PG-RAW|`delta=v`|普通有界残差修正，控制增加容量的收益|
|PG-ISO|`delta=rho*v`|同修正范数、保持原方向，控制单纯缩小修正幅度|
|PG-GEOM|`delta=delta_G`|研究候选：按预测敏感方向收缩修正|

其中`rho=stopgrad(||delta_G||/||v||)`。`||v||<=1e-12`时使用收缩算子的平均特征值`trace(T)/48`，T=`(I+4 Jbar.T Jbar)^-1`。零建议时三臂输出修正均为零。ISO与GEOM在**给定同一q、J、v时**修正范数相同；独立训练后的两模型不保证每个样本实际修正范数仍相等。

三个新臂都计算同样的J与候选几何量，RAW仅将其用于记录，ISO只取scalar rho。这样三个新臂的局部几何计算机会相同；不得称三臂或旧PM16严格等FLOPs。

将delta分成`delta_s,delta_mu,delta_l`：

- `s1=tanh(u_s+delta_s)`；
- `mu1=tanh(u_mu+delta_mu)`；
- `lambda1=lambda0*exp(delta_l)`。

最终仍为：

`prediction(n)=a0 + D(mu1+exp(-lambda1*tau)*(s1-mu1)) - D(s1)`。

**a0保持原头由s0,c输出，不从s1重算。**因此新增修正不直接修改起点，`n=K`时精确回到a0。全部公共网络仍端到端训练；这个约束不表示最终学习起点与旧模型相同。

## 6. 能证明什么，不能证明什么

### 6.1 可以直接证明与数值核验

- `I+4 Jbar.T Jbar`正定，解唯一；因`||Jbar||_F<=1`，特征值位于[1,5]，该线性系统的二范数条件数不超过5。
- 对给定同一个J和v，`||delta_G||<=||v||<0.25`。
- SVD分解下每个有响应方向乘`1/(1+4 sigma^2)`，故`||J delta_G||<=||J v||`。
- 该结论比较的是GEOM与原建议v，不保证GEOM的线性输出变化一定小于**同范数ISO**。
- s1、mu1仍有界，lambda1仍为正，起点约束不变。
- 固定几何probe保证查询重排、单独请求某个时刻、分批求值不改变该时刻的数学定义。

### 6.2 不能从上述性质推出

- 不能推出实际预测更准确；压低敏感方向也可能压掉有用修正。
- 只能约束**新增修正的局部输出变化**，不能声称原参数生成器、原编码器或完整输入Jacobian整体鲁棒。
- 模型可能通过原q0路径绕开新增层；因此必须记录新增层是否被使用。
- 一阶近似不能保证有限步非线性变化收缩。若局部Hessian有界，Taylor余项为O(||delta||^2)，但本任务没有已知全局常数。
- Jbar秩至多16；零空间中不受额外输出惩罚，也不是唯一潜在参数辨识。
- J是模型自己的响应，不是真实电池不确定性或物理敏感度；不赋予LLI/LAM意义。
- 对角坐标尺度、metric归一化、stop-gradient和固定beta都属于具体算法选择，不声称对重参数化严格不变。

本轮是同时检验上述候选机制与其预测价值，不要求先证明它是已确定的错误根因，也不把源验证交互显著作为启动训练的前置门槛。

## 7. 文献依据和创新边界

1. Amos & Kolter, OptNet, ICML 2017：将优化问题作为网络层，并研究其微分。本方案只用一个小型正定二次层；不是复现其通用QP求解器，也不声称首次使用优化层。原文入口：https://proceedings.mlr.press/v70/amos17a.html
2. Martens, JMLR 2020, New Insights and Perspectives on the Natural Gradient Method：讨论Fisher/Gauss–Newton、阻尼及几何。借鉴的是按输出变化衡量参数扰动；本方案不是已校准Fisher，也不是对模型权重执行自然梯度。原文入口：https://www.jmlr.org/papers/v21/17-678.html
3. 本项目四格证据：`report/backbone_flow_factorial_closure_v1/FINAL_EVIDENCE_REVIEW.md`，commit a60ce95f。它支持研究编码—预测匹配，但没有证明敏感度约束一定有效。

这不是已确认全新算法。基础二次正则和Jacobian度量均已有先例。拟研究区别是：把由当前电池预测函数确定的输出几何，嵌入VIQ条件化的潜在参数生成，并以同范数方向控制检验其独立作用。有效性和进一步新颖性均需单独建立。

## 8. 精确训练清单与预算

种子固定3407、2024；目标固定HUST、RWTH、ISU_ILCC、MATR。

|模型|每折种子|新增次数|
|---|---:|---:|
|PG-RAW|2|8|
|PG-ISO|2|8|
|PG-GEOM|2|8|
|**合计**|—|**24**| 

**新增总数24；每次至多4,000个成功AdamW更新；总上限96,000。**

复用PM16/M-F八个与A-Q八个历史selected，合计16个。统一评价40个单元。A-Q是竞争参考，不是PG方向控制。不得重复训练历史基线或据target选择更好的旧版本。

原初始化与预处理必须复用；新proposal用统一登记key `pcsa_pg_flow_proposal_v1`及每个seed产生未训练张量，同seed三臂逐位一致。参考模块接收最终整数seed，仓库集成采用已有`_seed(seed,key)`，并保存未训练完整初始化归档与哈希。

旧selected缺失只限制旧模型重放/诊断，记录NA或使用已有认证评价；不得因此自动增加新基线训练，也不得影响三个新臂已有数据条件下的连续执行。

## 9. 训练设置不另行搜索

- AdamW：lr=3e-4，weight_decay=0.01，betas=(0.9,0.999)，eps=1e-8。
- FP32，microbatch8，有效batch32，梯度裁剪1，无scheduler。
- 每100成功更新验证；沿FAIR原规则，1500之前不消耗耐心，之后10个不改善验证早停；最多4000成功更新。
- 原K100的encoded future MSE+anchor MSE；独立K40/60/80前向，同样BOTH损失乘0.25。
- 仅K100 source点权native MAPE选selected。不改source选择器；该选择器与目标宏风险不完全一致的限制披露。
- 全部原前端、Mamba、状态投影、generator、decoder和anchor可训练；不冻结已有trained模型，不用新真实标签、不做test-time adaptation。
- Linux/RTX A6000/Python3.11.9/Torch2.9.1+cu128/CUDA12.8环境类；保留原TF32/cuDNN/SDPA设置。每卡至多一个本轮训练worker，不跨Windows续训。
- 记录局部度量计算、线性求解的时间与内存。不得把同参数当同成本，也不按实测时间事后改变probe数。

## 10. 执行顺序：验收后必须进入训练

### P0：有限实现验收，不新增优化训练

1. 整合`PredictiveGeometryRefiner`，只修改参数生成后的接口，保持mask边界。
2. 核查每臂106237参数、新增5712参数，三臂同seed全公共张量和新proposal一致。
3. 验证零修正复现原未训练PM16，K40/60/80/100的anchor、query索引和隐藏位置一致。
4. 解析Jacobian对autograd局部导数，FP64和FP32；包含`-D(s)`以及tanh/log-rate链式项。
5. Woodbury对直接求解；正定、修正范数界、一阶输出界；ISO与GEOM同点同建议范数相等。
6. 零J、零建议、有限大rate、缺失prefix、batch拆分、query重排/子集；没有标签或未来mask作为几何输入。
7. metric为stop-gradient；修正非零后proposal、base参数、decoder和anchor梯度有限且路径正确。零初始化时首层暂时零梯度不能误报断路。
8. 合成反传可用，合成/真实debug优化器更新均不增加。严禁为了通过测试私自修改科学超参。

本会话参考模块已在CPU/Torch2.10.0完成17组基础合成检查，不能替代Codex的仓库集成和GPU验收，也不是PCSA训练结果。

### P1：24个新训练全部执行

封存数据、初始化、模型、训练和统计合同。按原稳定训练控制器进行，source-only选模。不得等待某个seed达到效果门槛再执行其余seed/模型。技术故障只按原轨迹恢复并披露成本，不新开一条有利初始化。

### P2：封存后统一评分与作用量分析

全部24个source selected封存，再统一评价target。保留旧目标研发曝光事实。输出40单元主表、各域、各seed、各窗口、同电池近远端及电池等权敏感性。

对每个新source selected一次有界遍历，保存聚合：proposal/actual correction范数、rho、J奇异值摘要、`||Jdelta||/||Jv||`、参数坐标修正量、实际非线性输出变化及一阶余项。固定权重关闭proposal得到自身BASE0诊断，不能替代重新训练的PM16；与原主臂比较时使用相同支持。

额外记录同一已训练实例内部RAW/ISO/GEOM三种计算读出的source诊断，明确是固定权重干预，不冒充三条独立训练。target不用于调阈值或决定新增任务。

## 11. 统计与结论出口

唯一主要机制比较：`R(PG-ISO)-R(PG-GEOM)`，target四域宏MAPE，正值有利于GEOM。按固定域内电池配对bootstrap10000次、种子20261105、先平均训练seed风险；主95%区间。该区间条件于固定已曝光四域和已拟合实例，不覆盖完整训练随机性或未知来源。

次要：GEOM对RAW、PM16和A-Q；native MAE/RMSE、每seed、每域、近远交集、全部四次删域敏感性。均标探索性95%，不把所有指标当同时覆盖。

继续投入参考同时检查：GEOM对ISO和RAW均有正向增益；对PM16宏MAPE至少相对改善2%、MAE下降至少0.0005；两seed宏方向均正；至少3/4域不出现总体恶化。窗口代价单独披露，任何均值都不能抹掉单域代价。该参考用于下一轮资源判断，不能取消本轮24次已授权训练，更不是论文录用标准。

结果解释：
- GEOM超过PM16且超过RAW/ISO：支持该固定预测几何层的独立实用增量；仍不证明物理机制或唯一创新。
- RAW也同样好、GEOM不超过RAW/ISO：收益支持新增容量或修正幅度，不支持方向性机制。
- 修正近零或作用量极小：不能声称几何层被有效使用，即使总分有微小变化。
- GEOM降低一阶输出变化却不降低误差：数学性质成立，任务效用没有成立；保留旧PM16，不扩大beta/radius网格。
- 来源/种子/时距反转：保留范围和反例，不删域、不做目标来源路由。

## 12. 必须交付

- `scripts/predictive_geometry_flow/`：模型、解析度量、训练、验收、评分、控制器；不要手改旧报告。
- `report/predictive_geometry_flow_v1/`：实验锁、文献与区别、验收、执行日志摘要、完整报告、研究决定。
- `results/predictive_geometry_flow_v1/`：PRIMARY_RESULTS、PER_SEED、PER_DOMAIN、NEAR_FAR_SAME_CELL、PRIMARY_COMPARISON、GEOMETRY_USAGE、FINITE_CHANGE_CHECK、TRAINING_LEDGER、COST、COMPLETE。
- selected、必要resume/optimizer/RNG、scaler绑定、预测/标签/mask与初始化归档存授权私有目录；远端只推可共享代码与聚合结果。
- 最终报告开头直接回答：三个新模型是否训练完成；PG-GEOM是否超过同容量RAW与同范数ISO；是否超过PM16；哪些域/时距仍有代价。

**不得以“继续核验论文、检查敏感度、等待用户确定预算”作为本文件的最终交付。这一轮已经明确要求训练24个单元。**
