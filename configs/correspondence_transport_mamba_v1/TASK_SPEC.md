# PCSA：跨圈对应驱动的局部记忆传输 — 新模型实验任务书

日期：2026-11-06。研究代号：CT-Mamba / Correspondence-Transport Mamba。这是候选设计，不是已验证原创方法。

## 0. 本任务替代什么，授权做什么

用户明确取消 PM16-META-MIX 的 seed42 补种子复验。本任务不执行该复验、不增加元学习训练、不修改原负结果。
从 `92f582437882dcfc9a160ba445c819d911e70e94` 建立新分支 `codex/correspondence-transport-mamba-v1`。

本任务授权：实现下述三个新网络，完成有限数学/接口验收后，连续完成24次新增训练与统一报告。不是零训练评审，不在文献梳理、缓存生成或首个训练完成后等待新的授权。真实环境的工程错误应修复后按同一身份恢复；不因中途分数不好取消剩余单元。不可恢复的错误如实报告，不伪造完成。

新增：3网络 × 4折 × 2种子 = 24次；每次最多4000次成功AdamW更新；新增上限96000次。
复用：现有Linux PM16与Attention–Query各8个对应单元；总评价40单元。任何旧工件确实不可用时标NA，不能未经授权补训。

## 1. 固定问题与信息边界

- 部署输入：最早100条provided records的合法VIQ与point_mask。这里不把记录坐标重新命名为已认证的物理循环/物理时间。
- 不输入真实SOH100、历史SOH、温度、材料、倍率、协议、来源ID、真实未来长度；SOH仅用于原有训练监督和评分。
- 四个LODO目标：HUST、RWTH、ISU_ILCC、MATR；每折source仍为其余9来源。
- 继承原身份名单、source train/val、scaler、目标encoded/native变换、合法支持、128个101–5000 query与dense插值评分。
- 继续原BOTH：K100主损失 + 0.25×K40/60/80辅助未来与学习起点损失。禁止META、BAL、COORD、PG、硬共享、EPO、Carry、QSR。
- 未来Flow、r16、原状态/条件映射和anchor/decoder接口保持不变。不是新预测头实验。
- point_mask上游静态容量阈值等既有限制继续披露，不能声称整个加工链完全不涉及元数据。

## 2. 问题和可以被反驳的假设

当前 `StateDynamicsFlow.local_encode` 将每圈、每相位15个局部token池化后，再做跨记录建模。局部Mamba确实可以在池化前编码位置关系，因此不能声称它必然完全丢失局部信息；但计算图没有显式保留跨圈局部区域的对应记忆。

候选假设：当VIQ局部形状或位置随记录变化时，按输入曲线对应关系搬运区域记忆，比固定位置记忆更有预测价值；显式保留位移描述，可能比只读取对齐后残差更好。

不把位移自动解释成老化、不把幅值自动解释成健康；二者均可能混合工况、噪声和退化。首版保留原全局通路，不对任何一项强制物理命名。

## 3. 已核对文献与新颖性边界

1. BatteryMFormer，KDD 2026，§3.1与附录SOC定义：已做SOC区间的跨循环局部演化，不能把“局部+全局双通路”当作首次。
   https://arxiv.org/html/2605.27044v2
2. SambaMixer，2024预印本/2025 IEEE Access：已有电池Mamba、anchor重采样和时间位置编码；不是本任务的原创部分。
   https://arxiv.org/abs/2411.00233
3. Soft-DTW，ICML 2017，§2与附录A：给出DTW的单调路径表达及软化版本。本轮采用其讨论的经典最小代价路径，而不采用软分布；对应来自固定输入，不需要对齐层反传。SOH误差定义不变。
   https://proceedings.mlr.press/v70/cuturi17a.html
   https://arxiv.org/html/1703.01541
4. TrajGRU，NeurIPS 2017，§3.3式(4)(5)：已有warp前一隐藏状态再递推，绝不能宣称“首次提出记忆搬运”。
   https://arxiv.org/html/1706.03458
5. AlignMamba，2024预印本，§3.2–3.4：OT对齐特征后再Mamba融合，说明“配准+Mamba”不足以成立新颖性。
   https://arxiv.org/html/2412.00833
6. Functional Registration and Local Variations：相位/幅值分离需要额外可辨识条件；不能借注册映射宣称恢复真实电化学状态。
   https://arxiv.org/html/1702.03556
7. AP-FAE，2026-09预印本，§3–4：已有幅值和相位的分离表示及恢复误差分析，不能把两条语义分支当作首次。
   https://arxiv.org/html/2609.34207v1
8. STAR-Mamba相关作者预印本检索显示DTW/IC结构位移和Mamba已有组合；完整下载受限，本次不能声称已核对其全部层设计。
   https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7025867

候选差异仅在：严格VIQ前缀任务中，使用同一电池相邻观测的有序对应，迁移局部选择性SSM记忆，并显式保留位移；通过同结构控制区分“仅对齐输入”和“真正改变历史记忆传递”。组合是否达到论文原创要求尚未证实，必须与这些先例准确对照。

## 4. 固定网络

### 4.1 保留原全局通路，旁接局部区域记忆

现有输入 `[B,100,2,150,3]`；原局部token为 `[B,K,2,15,64]`，记为T。

原全局通路完全保留：每圈池化→现有跨记录Mamba→mean/last→`h_global:[B,128]`。
新区域通路读取池化之前的T、当前/前一圈的VIQ片段均值、mask和下述对应W；不额外执行第二个局部Mamba前端。

区域通路输出 `h_region:[B,128]`，经一个无bias的128→128融合层：

`h = h_global + Linear_region(h_region)`。

该融合层权重初始化为0。之后所有旧state_projection、condition_pool、generator_f、anchor和Flow使用h。
初始输出应与原未训练PM16精确/原容差一致。零融合不代表新分支第一步已获得梯度；第二步以后的梯度和作用量必须记录。合成梯度验收可临时设置一个固定非零融合矩阵，然后恢复正式初值，不能用真实数据调参。

### 4.2 相邻圈有序对应W：纯前缀信号，固定算法，无新标签

每相位独立；仅在记录k与k−1之间对齐。15个patch，每patch10个点。
- 使用合法点的VIQ均值描述符 `z[k,p,j]:[3]`。
- 对齐成本中的V/I/Q必须采用跨patch共享的通道尺度。若现有raw是位置相关标准化后的值，先按已认证scaler恢复合法前缀原值，再用仅source-train前100合法点拟合的3通道均值/标准差进行匹配标准化。该变换仅供匹配和残差描述，原网络输入及其scaler不变。
- 标准差为0的通道scale=1；不得除以1e−6制造巨量值。
- 下标坐标 `u_j=j/14`，j=0…14；不能称其为SOC或物理时间。
- 有效patch：原10点中至少1点合法；保留合法比例rho。

完整patch索引上的成本：
`C[j,l] = mean_c((z_k[j,c]-z_prev[l,c])**2) + 0.25*(u_j-u_l)**2`。
只允许 `abs(j-l)<=3` 的匹配，边界宽度3为工程设置，不作物理常数解释。
对各相位压缩到有观测的patch有序列表；保持原j、l计算成本和band。用步型(1,0)/(0,1)/(1,1)的单调路径，从首有效点到末有效点，执行经典最小代价动态规划。三种转移代价相同时固定优先级为对角、增加当前记录索引、增加上一记录索引，不随机破平。

将最小代价路径回填为15×15二值占用矩阵E，再逐行正规化为W。有效行满足非负、行和1；W不保证列和1。
本轮不使用软路径平均，避免对完全相同的曲线也因为对齐熵而反复混合记忆。相同有效支持、相同描述符时，对角成本为0，位置惩罚使非对角成本严格为正，因此应唯一返回identity。路径的一对多行仍为归一化平均，这是明确的近似，不能声称恢复唯一物理对应。

不存在完整合法带内路径时：只在相同j且双方patch合法的行用identity，其余行全0；记录fallback。不得放宽band到结果更好、跨充放电相位强行匹配或用未来记录填洞。
k=1、上一相位完全缺失时W=0，pair_flag=0。当前无效patch的memory/output清零。只使用相邻记录，不另选“看起来更容易”的参考圈。

W不学习参数，不对它做模型反传，可在每折scaler确定后按纯输入缓存。K40任务只消费k<=40的对应；任何计算不得用K之后的信号决定当前对应。匹配缓存不得依赖SOH、future mask或未来有效长度。测试输入匹配按冻结相同规则执行，禁止以测试分数修正规则。

### 4.3 不丢弃位移：输入特征

对有效pair：
`r[k,j] = z[k,j] - sum_l W[k,j,l]*z[k-1,l]`，3维；
`d[k,j] = u_j - sum_l W[k,j,l]*u_l`，1维；
`ent[k,j] = -sum_l W*log(W) / max(log(number_valid_prev),1)`，1维。它只描述该路径行的匹配分散度，不是概率校准后的对齐不确定性。
另有rho和pair_flag各1维。
无pair时r,d,ent全0，pair_flag=0；这不是把缺失电信号当实测0，显式flag必须参与。

FULL/FEAT输入 `[T64,r3,d1,ent1,rho1,pair1]` 共71维，Linear(71,32)。
NODISP输入删去d，为70维，Linear(70,32)，少32个真正活跃权重；不得注册一个永久零输入列凑等参数。

NODISP只是没有显式位移描述；W及原token仍可能包含位移信息。结果不能解释成“移除所有相位信息”。

### 4.4 区域选择性SSM与记忆搬运

每相位每patch保留状态 `[H=4, head_dim=16, d_state=8]`，共512个标量。
新block使用d_model32、expand2、d_inner64、d_state8、headdim16、d_conv1；一层。LayerNorm32→选择性SSM→残差Dropout0.1。
参数命名和投影参考现有DenseMamba2，但本分支用显式递推，不冒充原fused内核。

当前token投影为z_gate、x/B/C、dt；d_conv1只作同点depthwise变换和SiLU，没有跨记录卷积缓存，因此不存在“缓存没有同步搬运”的歧义。

Mamba式更新：
`Sbar[k,p,j,h,:,:] = sum_l W_state[k,p,j,l] * S[k-1,p,l,h,:,:]`；
`delta = softplus(dt + dt_bias)`，`A_h=-exp(A_log_h)`；
`S[k,j,h] = exp(delta[k,j,h]*A_h)*Sbar[k,j,h] + delta[k,j,h]*outer(x[k,j,h],B[k,j])`；
`y[k,j,h] = S[k,j,h] @ C[k,j] + D_h*x[k,j,h]`。
然后采用原GatedRMSNorm与out_proj64→32，残差输出32维。

- CT-FEAT：W_state为固定索引identity，在对应前后patch有效时连接；W本身仍用于r/d/ent特征。因此它是有对齐特征、无记忆搬运的强控制。
- CT-NODISP：W_state=W，删去显式d输入，其他相同。
- CT-FULL：W_state=W，使用完整71维输入。

当前patch无观测则输出和该row状态为0。当前有效但无上一有效对应时从0状态写入，不跨缺失段捏造持久电化学轨迹。
所有同phase patch共享block参数；充放电共享权重但保持原phase embedding，绝不互相搬运状态。

### 4.5 区域读出与融合

每个phase：在有效patch上，对每圈32维输出求均值；再取该phase的有效记录均值与最后有效记录输出，各32维。
两个phase拼接得到128维h_region。没有有效phase时对应64维置0；保留mask约定。
融合矩阵128→128，无bias、零初始化。融合后再调用原PM16所有后端，Flow不修改。

此设计在局部跨圈记忆形成后才做区域汇聚，并保留全局水平信息通路。不是直接把平均池化替换成Attention后命名新模型。

## 5. 参数与计算边界

以上模块精确按当前DenseMamba2构造时，新FULL/FEAT分支预计参数：
- Linear71→32：2304；
- LayerNorm32 + 一层d32 Mamba2(d_state8,conv1,expand2,head16)：7084；
- 无bias融合128→128：16384；
合计25772。原PM16为100525，FULL/FEAT预计126297，NODISP预计126265。
这些是按明确构造的账目，Codex应在P0实数核对；不能为符合数量而增加闲置参数。若继承库实现改变，只允许修复到这份算子定义，不依target分数改宽度。
三臂同公共初值、同新分支初值。NODISP的输入投影从FULL初始矩阵删掉d列，所有其余新张量保持一致。

动态规划与记忆传输都涉及L²，本例L=15固定。不能宣传标准Mamba的端到端fused线性复杂度或保证提速。记录wall time、显存、每更新数据量和失败成本。

## 6. 理论支持与限制

(1) 池化是多对一。对池化前token的改变+v与−v可以在均值中抵消。仅说明后端无法恢复已经映射到同一表示的差异；不证明旧局部Mamba一定没有提前编码这些信息。

(2) 位移不能先验视为噪声。若x_k(u)=f(u−d_k)，完全对齐后的幅值可相同；只保留对齐结果无法区分d_k。如果目标依赖d_k，位移丢弃会消除可预测信息。例子不证明真实位移都是退化。

(3) 对固定对应，W非负且每行和≤1时，在patch维的混合范数`max_j ||S_j||_F`下，`||WS|| <= ||S||`。这不是Frobenius全局不扩张保证，也不是最终预测误差界。

(4) 条件于相同写入和同一衰减，真实对应W*与估计W的状态误差有
`E_k <= alpha_k E_{k-1} + alpha_k ||W_k-W*_k||_infty ||S*_{k-1}||_max`。
它说明错误对应可以注入记忆误差；没有证明估计W接近W*。

(5) 若局部槽位仅重新标记为P_k，传输算子应变为P_k W_k P_{k-1}^{-1}，则记忆搬运在新坐标下保持一致。此为该运算的坐标关系，不是带原位置编码和近似配准的全网重采样不变性定理。

## 7. 新模型实验矩阵

三个新模型均用原BOTH、非META训练，不使用任何新自监督标签或额外损失。

- CT-FEAT：有局部记忆和配准特征；固定索引递推。
- CT-NODISP：搬运记忆；没有显式d通道。
- CT-FULL：搬运记忆并保留显式d。

四折×seeds3407/2024，24次均执行。原PM16与A-Q各8个复用。
唯一主要结构比较：R(CT-FEAT)−R(CT-FULL)。
预登记关键次比较：CT-NODISP对CT-FULL、原PM16对CT-FULL、A-Q对CT-FULL。
不要求模型名必须赢；只超过PM16而未超过CT-FEAT时，不支持记忆搬运独立作用。

## 8. 训练与评价

- Linux/A6000环境类锁定；FP32；TF32关闭；有效batch32；microbatch8；AdamW lr3e−4 wd0.01；grad clip1。
- 原BOTH future/anchor均为encoded MSE。0.25辅助权重只乘一次；full effective batch分母正确，禁止改变为来源等权。
- 每100成功更新验证；原1500更新warm phase、之后10次不改善早停；每单元最多4000成功更新。
- 只按原K100 source-validation full point-weighted native MAPE选择。完整24个source选择封存后再统一评价target；所有旧target历史曝光如实保留。
- 主指标：四域等权、域内电池等权、先平均同电池seed风险的MAPE，同时native MAE/RMSE。不得混入旧seed42。
- 主要比较95%域内配对bootstrap（10000，seed20261106）；明确条件于已拟合种子/固定域。次比较探索性，不能声称覆盖整个研究多重搜索。
- 每seed每domain、battery-equal、全部固定删一域、近101–200/远501–1000共同电池、尾段与合法支持均报告。

## 9. 有限验收后进入训练，不能只交付诊断

P0只允许合成与纯前缀缓存检查，不进行真实数据调参训练：
1. W非负、valid行和1、invalid行0；充放电不跨相位；越界fallback登记。
2. 小矩阵枚举单调路径的最小代价与DP一致；同支持完全相同曲线必须返回identity，无时变信号时不能无故扩散记忆。
3. W_state=I时与逐区域serial SSD参考一致。
4. 隐藏patch槽位重标记的代数测试；已知移动标记的状态搬运测试。
5. 同W和零位移时FULL/NODISP在映射共享张量后数值一致。
6. 零融合恢复原PM16；非零合成融合时新模块梯度存在；随后恢复正式零融合初始化。
7. 真实合法输入与非有限值规则沿原契约；K之后NaN/大值不影响当前前缀输出。
8. 查询置换/分批一致，n=K严格返回学习anchor；无标签进入forward。
9. 三臂参数、共同张量、无闲置列核验；不调用未声明future观测。
10. GPU单microbatch前反传通过；不依据目标分数或验证得分改变对齐band/成本权重。

## 10. 机制诊断与反例

在已训练source-validation上一次有界诊断，之后再看封存target：
- W位移/熵/fallback分布；同prefix单元间共同支持。
- 新区域融合相对全局summary范数；是否近乎被关闭。
- 固定FULL权重将W_state改I，但保持r/d/ent不变，分离记忆传递路径的依赖。
- 固定FULL权重将显式d置0，保持W和所有其他特征不变；只是依赖性诊断，不替代重新训练消融。
- 合成固定幅值改变位置、固定位置改变幅值：验证算子能区分设计的两类输入。不是生成真实电池标签或实验效果。
- 对应图不能单凭可视化被称作真实电化学对齐。禁止用某个target误差自动路由是否开启分支。

## 11. 结果出口

- FULL超过FEAT、原PM16与必要竞争对照，且多个来源/种子同向：支持进一步研究该具体传输层；不自动宣布论文创新已经成立。
- FULL仅超过原PM16但不超过FEAT：收益可由增加区域记忆/对齐特征解释，记忆搬运不成立。
- FULL不优于NODISP：显式位移通道未证明必要，但不等于位移信息完全无用。
- 仅某来源改善：保留适用范围，不能按dataset路由或删域。
- 新区域分支几乎不起作用：不宣称该层承担了预测功能。
- 对齐不可靠或性能无增量：结束这一配置，不自动更换对齐成本/band、加老师标签或寻找seed。

所有决定先报告效应量、种子/来源/时距，不能用单一“未晋级”替代科学结论。此任务结束不授权补seed42或第四网络。

## 12. 交付文件

`report/correspondence_transport_mamba_v1/`：METHOD_AND_PRIOR_ART、THEORY_AND_LIMITS、IMPLEMENTATION_ACCEPTANCE、FINAL_RESEARCH_ANSWER、FINAL_EVIDENCE_REVIEW。
`results/correspondence_transport_mamba_v1/`：24次fit台账、复用身份、PRIMARY_RESULTS、PER_DOMAIN、PER_SEED、WINDOW_RESULTS、SAME_CELL_NEAR_FAR、CORRESPONDENCE_AND_STATE_DIAGNOSTICS、成本与执行环境表。
模型、resume、optimizer/RNG、每电池预测、label/mask及对应cache只保存在授权私有工件；公开仅代码/配置/聚合与脱敏身份。

这份文件规定模型与24次预算；文献和实现审查是同一任务的前置环节，不是停在零训练的理由。本次在对话中只完成设计，没有运行私有训练，也没有宣称上述测试已通过。
