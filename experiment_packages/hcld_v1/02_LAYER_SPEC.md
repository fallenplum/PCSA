# 02 HCLD逐层规格

**这是待实现规格，不是已经跑通的模型代码。** 第一载体是小型Transformer。Mamba2、xLSTM仅替换局部时间编码器；Neural ODE仅在后续替换趋势演化模块，不同时堆叠。

## 1. SOH分支

`S[B,100] → Linear100→128 → GELU → Dropout0.1 → hS[B,128]`。

SOH直接头：`Linear128→128`，加一次`z100`，得到`qS[B,128]`。这与历史小MLP的功能结构相同，但数据版本变更时必须从头训练。保留强SOH能力不等于保证联合训练性能不劣。

## 2. VIQ局部patch

`[B,100,2,3,150] → [B,100,2,15,30]`，patch length/stride都为10，不跨阶段边界。

30个源标准化VIQ数值，拼接patch有效比例1维，`Linear31→64→GELU→Linear64→64`。加learned phase embedding与phase内position embedding；记录序号位置编码此时不加。

源统计只用训练前缀，保留幅值，不默认每个patch各自除以标准差。零方差/极小方差使用固定数值保护，记录平坦通道。无效数值先mask再运算，不使用NaN×0。

## 3. 内容区域读取：不把固定slot当同一电化学位置

每个阶段8个可学习region query，跨100条记录共享。Q不依赖SOH，保证RAW分支本身没有完整SOH捷径。对每条记录的15个patch读取：

`Qreg[2,8,64]`；`K,V[B,100,2,15,64]`。

四头cross-attention，head_dim16：

A(k,p,l,j)=softmax_j( Q(p,l) K(k,p,j)^T/sqrt(16) + beta*log(max(c(k,p,j),1e-3)) + hard_mask ).

输出Z(k,p,l)=Wo Σj A V。只有有效patch参与；全无效phase行短路为0并返回invalid，不计算all−inf softmax。输出无query残差；全零/缺失RAW不能由learned query伪造曲线内容。

H_ALIGN/H_FIXED的beta=0；H_FULL的beta=softplus(b_raw)，初值1。硬有效mask对所有组一致，soft-quality只反映观测覆盖，不被解释为校准信任度或电化学可辨识性。phase各自8queries，阶段间不互相读。

**含义边界：** region是任务学习的内容区域，不保证固定电压峰、真实SOC或退化机理对齐。共享query只提供跨记录的软对应偏置。15→8压缩、query塌缩、区域身份漂移必须诊断。

固定位置对照H_FIXED：用预先固定的8个phase内采样区域权重汇聚15patch；保持后续16条局部时间序列/维度/decoder相同。删除的attention参数真实计数，并用普通全连接/卷积的活跃容量对照检查，不用闲置参数凑数。

## 4. 在表征读取之后计算演化差分

将两phase合并：`Z[B,100,16,64]`。

`ΔZ_k=Z_k−Z_(k−1)`，首条为0；任一端无效则差分为0并有valid flag。它是学习表征的变化，不是measured dQ/dV。

`concat(Z, ΔZ, valid_abs, valid_delta)`为130维，`Linear130→64 + GELU`，再加固定sinusoidal记录位置编码。这样不先对跨电池未认证坐标的原始patch逐值相减。constant Z的差分单元测试应为0；模型仍可根据序号和人口规律预测下降，不能强制constant RAW必有constant未来SOH。

reshape为`[B*16,100,64]`。所有region共享同一时间编码器，避免16套独立网络。

## 5. 局部演化骨干（首轮唯一配置）

2层pre-LN Transformer Encoder：d_model64，heads4，FFN128，GELU，dropout0.1，batch_first。

无future token，全部输入位于K100前缀；可在该前缀内使用双向attention，这不等于越过K100。若另做在线逐步状态，必须另加causal mask并重新登记。

对每个region在有效时间上masked mean和last-valid拼接128维，`Linear128→64 + GELU`，得到`T_R[B,16,64]`。无有效region为0/invalid。禁止先全局平均VIQ再学习跨记录变化。

## 6. 健康/时距查询

未来固定节点对应偏移h=grid−99，时间特征为[h/5000, log1p(h)/log(5001), h/(h+100)]。

`query=MLP([hS, time3]):131→64→GELU→64`，形状`[B,128,64]`。

一层四头cross-attention读取16个局部演化token；K/V投影64→64。可用性为region在前缀内的有效覆盖均值：hard mask对各组一致；soft bias只在quality版本使用。soft bias不接收未来mask/序列总长。

将`[query, attended, query*attended]`拼为192维：`Linear192→64→GELU→Dropout0.1→Linear64→1`。每个query共享此MLP，得到interaction correction。

`qJoint = qS + correction`。最后Linear非零小初始化（weight Normal(0,1e−3), bias0），没有全局零gamma，没有永久冻结主干或stop-gradient。全部真实未来预测损失可更新SOH、region读取、时间编码和融合参数。forward全部RAW无效的行强制correction=0，精确退回qS。

这是训练内联合网络，不是训练完固定主模型后的后处理；加法路径是优化选择，不宣称创造新的观测信息。

## 7. 辅助RAW预测与普通融合控制

RAW head：对有效region均值64维，`Linear64→128→GELU→Dropout0.1→Linear128→128`，只加同一z100，不读取完整S；名称应写RAW+anchor而非纯RAW。

B_CAT共用SOH/RAW编码器，拼`[hS128, mean(T_R)64]`，`MLP192→128→128`直接预测残差。相同辅助头、损失与更新预算；不要故意给concat更少训练。

B_ENS：独立训练B_S、B_R，用source-val在a∈{0,.25,.5,.75,1}中选一个task级权重；不同域不得用test score选择权重。无新增neural fit，但搜索次数和两个模型推理成本报告。

## 8. 学习策略

- 不预热组：从epoch1用L_joint +0.1L_S+0.1L_R，所有分支联合训练。
- H_FULL预热：前30epoch仅L_S+L_R，融合参数不更新；epoch31开始联合目标。总budget仍最多300，不是额外加30。SOH/RAW optimizer状态保留，融合state从首次更新起记录。两个分支看同一批电池，各自直接预测真实源未来，而不是互相蒸馏或重建未来RAW。
- 多目标只是拟议优化策略，不能称MCR/Data Remixing的完整回归复现。不得把RAW独立不如SOH设为停止整个网络的门槛。
- 辅助loss可能损害协同；若证据触发，分别检查λ_R=.01及0，而不是强制两路误差/梯度相同。

## 9. 物理头：只在独立P3检验

第一轮明确保留直接head，物理输入偏置只有phase边界、幅值/单位、前缀信息、状态锚点及有效性mask。先不加ICA/DVA、严格单调观测输出、Arrhenius、SEI方程或RUL。

第二阶段对同一融合表征比较：

1. 直接head；
2. signed-rate趋势+有界残差（参数化控制）；
3. nonnegative-rate趋势+有界残差（先验候选）。

物理启发候选在真实SOH单位下：

τ=h/1000,
D(τ)=∫_0^τ softplus(a(u))du,
s_hat(h)=s100*exp(−D(τ)) + ρ*h/(h+50)*tanh(b(h)).

在[0]+128个固定query节点计算rate，用非负rate的trapezoid累积保证离散趋势不增。ρ起点0.02真实SOH单位；只在source-only开发可比较0.01/0.05，不能按inner修改。b的时域表示用16个固定残差节点插值，b(0)=0。signed控制只将softplus(a)换成a，其他相同；其趋势没有不增限制。

分解不是唯一物理辨识，b不是已确认的容量恢复，a不是SEI速率。积分形式不是自动的Neural ODE。只有另用latent ODE dz/dτ=fθ(z,τ,context)，并记录solver/NFE/tolerances，才称ODE版本。

ODE备选：latent32，RHS(32+64+3)→64→32，两层tanh；context来自同一前缀，禁止喂真实未来I/T。先用固定RK4在固定网格比较，必要时半步长检验数值收敛。报告最大误差、梯度、NFE及时间，不把求解器误差当模型性能；不能推断真实非自治驱动已被识别。

若trend和residual彼此抵消、大量达到ρ边界、锚点噪声放大、近端/拐点误差恶化：按失败手册处理，不强制保留物理头。

## 10. 替换骨干接口

输入/输出`[B*16,100,64]`不变，只换第五节；不同时更换区域数、输出头和loss。

- TCN：3个depthwise-separable residual block，kernel5，dilation1/2/4，dim64；容量/感受野显式记录。
- Mamba2：官方Mamba2模块，起点d_model64,d_state32,d_conv4,expand2,headdim16,ngroups1；2个residual block。dt/A/D官方no-weight-decay规则保留。参数形式已核对，但该小配置与本机kernel尚未运行，必须P0检查，失败不静默换模型。
- xLSTM：原NeurIPS系列xLSTMBlockStack的小型mLSTM两块，dim64、4heads；先用可验证native实现。不加载7B语言权重，不将Large与原NeurIPS版本混称。

Mamba可用local-reset消融看状态记忆；xLSTM可比GRU/普通LSTM；这些是有条件的机制检查，不预设递推必胜。算法容量接近只是一种公平性，文献baseline同时给充分调优版本。
