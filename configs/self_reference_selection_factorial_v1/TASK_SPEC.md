# 自参考选择路由Mamba机制验证 V1

本执行合同依据用户在本会话直接给出的完整任务书转录。仓库fallenplum/PCSA，基点4f71b123de5d90fb3037078aa823adae1d8110a7，新分支codex/self-reference-selection-factorial-v1。

## 问题与预算

检验保留原始幅值为内容、让自参考视图决定局部Mamba的部分选择参数是否改善跨来源SOH轨迹。分别检验普通归一化、普通双视图融合、delta/B/C主效应及组合，以及超过原PM16的实用价值。容量捷径的存在属于待检验问题。

9个新配置×4LODO×2种子为72次新增训练，复用8个原PM16形成80个主评价单元。新训练最多4000成功更新/次，总上限288000。所有新配置由认证未训练PM16公共初值开始端到端训练，所有参数参与学习。update0恢复原从头训练规则，不参与选模。

## 固定任务

仅合法前100条VIQ及point mask，主K100、辅助K40/60/80，HUST/RWTH/ISU_ILCC/MATR四个LODO，每折其余九个来源，原train/val/测试电池、标签、SOH编码、mask、原scaler和128query/dense评分身份保持。seed3407和2024。保留mean+last、r16初态、原generator、预测anchor和解析Flow。真实SOH100、温度、化学、额定容量、协议、dataset ID、未来寿命/有效长度均不进入部署输入。provided records保留其记录含义，上游phase mask静态容量阈值及四域研发曝光继续披露。

## 视图合同

R完全复用原source-train通道标准化数组，不重新拟合原scaler。物理X为V/A/Ah，读取同一授权C缓存的RAW和point_valid，其他C特征不解码。

qref只用记录1–20。每记录每相位至少10个合法Q点，以FP64线性分位数q95−q05计算跨度，有限且大于1e-8Ah有效。相位0有至少3条有效跨度时优先选0，否则选相位1且也须至少3条。qref为被选相位有效跨度的中位数。相位索引保持缓存原定义。参考失败时N=R精确回退，保留电池，不以后续记录补参考。fallback标志和qref不另作网络输入。

参考有效时，在物理坐标计算(V,I/qref,Q/qref)，I/Q再由该fold有效reference的source-train电池、前100条全部合法点拟合新scaler。沿用原within-cell M2稳定合并方法，FP64统计、最终FP32输入。N的V直接复制R.V。所有记录、相位和四cutoff共享同一个qref。该尺度属于观测Q跨度，不等同额定容量，I/qref只作为变换坐标。标签和输出不随qref归一化或反变换。部署包装器由物理VIQ和固定两个scaler重建R/N。

## 网络合同

仅改局部StandardBlock/MaskedMamba2。每相位15patch，输入每patch30VIQ+10mask，token64，H4/P16/N4，x/z64、delta4、B/C各4。共享同一个embedding、phase/position及局部LayerNorm，保留原in_proj、一个原depthwise卷积、SSD、Gated RMSNorm、out_proj、dropout。跨记录Mamba和后续Flow架构保持。

两次共享投影得到R/N参数。z和x以及残差取R，按配置取对应B/C/delta投影切片，在原单个depthwise卷积之前组合(xR,Bselected,Cselected)。卷积按通道depthwise，原mask/silu/split/softplus规则保留，选择路径正常反传。SR组原路径长度取R。SR-000即原PM16，复用8个。

新增SR-100/010/001/110/101/011/111各8次，共56。编号依次为delta/B/C是否取N，其余取R。各100525可训练参数。NORM为N作为原PM16全部输入，包括路径长度从N计算，8次、100525参数。FUSE由共享embedding得到uR/uN，uF=uR+Linear128to64([uR;uN])，融合层weight/bias零初始化，普通局部Mamba读取uF，后续原路径长度取R。FUSE新增8256，共108781参数、8次训练。该控制容量更大，保留完整融合能力。

所有SR仅公共参数初值相同，视图不同使初始输出通常不同。FUSE零初始化恢复原PM16。共享参数不等于计算量相同，记录时间、显存、推理和额外投影成本。

## 数学与验收

局部S_t=exp(A*delta_t)*S_(t-1)+delta_t*x_t*B_t^T，y_t=S_t*C_t+D*x_t。delta同时影响保留和写入，B为写入方向，C为线性状态读出，后续z/归一化/残差继续存在。共同物理缩放g_a(V,I,Q)=(V,aI,aQ)，参考有效且阈值/参考支持/mask稳定时qref随a缩放，N保持。SR111的delta/B/C及局部K保持，K_tj=delta_j*(C_t^T B_j)*exp(A*sum_(j+1..t)delta)。K可为负，按带符号混合核解释。整体输出仍能通过R内容、z、残差、路径长度和后续网络利用幅值。

部分路由只检验对应参数不变性，SR100只delta/衰减，010只B，001只C，011为B/C/乘积，110为delta/B，101为delta/C。fallback和阈值变化单独统计。近零K同时报告绝对变化及相对变化，epsilon固定1e-12。

P0只用source，报告参考可用率、phase/fallback、qref分布及N数值范围。固定ID哈希source-val子集，对预训练原PM16施加a=.5/1/2，仅合法物理I/Q变换、mask固定，记录参数、K及预测变化，scaled输入不赋予原真实SOH标签。

有限实现验收包括SR000相同权重/输入/随机状态的前向和梯度恢复、参数共享、数量、无效值运算前清理、cutoff后NaN隔离、21条后Q不改变qref、SR111核不变性、I-only变换无强制不变条件、真实梯度路径、确定性视图不改变batch次序、原Flow和完整batch分母。硬故障修复后完成整批；P0图形或敏感性结果不用于取消配置。

## 训练与运行

AdamW lr3e-4/wd.01/betas(.9,.999)/eps1e-8，无scheduler，batch32/micro8，FP32，clip1，每100成功更新验证，1500步后重置耐心，后续10次无改善，最早2500停止。source K100 native point-weighted MAPE选模，1e-12内并列选早，update0不参与。原encoded未来MSE+anchor MSE+.25*(独立K40/60/80未来MSE+anchor MSE)，辅助按原顺序轮换，合法分母为完整effective batch。源训练全部72完成并封存后做source机制，再统一target。完整模型/fold/seed运行次序、scaler、初值和数据锁在训练前封存。

P2子集按sha256('pcsa_sr_selection_source_subset_v1/'+batteryID)排序每fold最多32，所有模型/种子同一组，记录位置1/5/10/20/40/60/80/100，合法相位patch。尺度a=.5/1/2，记录K及delta/B/C的绝对/相对变化、原128query预测变化，reference有效、fallback、阈值/支持变化分别描述。该检验是结构和输入依赖，不赋予scaled输入新SOH标签。

## 统计

主候选固定SR111。主比较PM16−SR111、NORM−SR111、FUSE−SR111，正值有利候选。三个比较同一family，普通95%和Bonferroni98.333333%条件区间均报告。配对电池bootstrap10000、seed20261107，先同一电池两seed风险均值，再域内平均、四域等权。保留native MAE/RMSE、MAPE、电池等权、逐域逐seed、六窗口、同电池近远端、reference/fallback及四种描述性删域。

因素效应E_delta=.25 sum_(b,c)(R0bc−R1bc)，B/C类似。I_deltaB=.5 sum_c(R10c+R01c−R11c−R00c)，另外两对同理。三因素交互固定为R000−R100−R010−R001+R110+R101+R011−R111，即C启用前后的delta/B协同差。七项均为预登记探索性，给出每域每seed及条件区间，不以其中最好者替换SR111。

条件区间的范围为固定已曝光域和已拟合实例，训练随机性、历史搜索及未知来源的推广单独限定。报告全部正负效应、支持数、风险与代价，不删除不利来源或电池。

## 保存与文献

私有保存数据、两个scaler、物理和R/N身份、完整checkpoint/optimizer/RNG、逐电池预测标签mask、训练历史、机制数组与复算。Git发布新代码、SPEC/锁、测试、脱敏聚合和执行报告，不包含原始数据、权重、凭证或私人绝对路径。

Mamba2的并行投影和SSM混合矩阵联系已有先例，https://proceedings.mlr.press/v235/dao24a.html。实例归一化及其信息损失问题可参照RevIN https://seharanul17.github.io/RevIN/ 与Non-stationary Transformers。电池双流已有SambaMixer https://arxiv.org/html/2411.00233v1 等工作。贡献假设限于特定观测尺度变换下的选择参数信息来源限制及其相对预处理/融合的实证增量。

本轮结束后停止，不追加参考窗口、维度、骨干、损失、种子、后处理或关闭支线。
