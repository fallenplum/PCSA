# N39：Joint Trajectory Decoder 架构与冻结协议

## 1. 研究边界

基于 PCSA N38 提交 `0e68f5b09b566746fa3e5cf7047a4959acf293af`。
本阶段仅替换 Decoder：固定 BatteryLife 缓存、RAW+SOH 输入、K=100、SOH100 Anchor、原四层 Transformer、原训练损失和完整未来 MAPE。
Encoder 与 Transformer 的**结构、初始权重和训练规则**相同，仍进行端到端训练；不冻结已训练权重、不做预训练、不重启优化器。
六 Baseline 及旧实验保持原始结果。本阶段是 source-internal 结构筛选，不是新的 outer LODO 主表。

## 2. SADT 的结构局限与近期文献

原 SADT 并非统计意义上独立预测每个未来点：128维输出共享同一个隐藏层，天然存在共享历史信息。
准确的结构局限是：历史被池化为一个128维向量后，各未来点通过不同输出行产生；Decoder 没有显式的时间坐标共享函数，也没有未来点之间的特征更新操作。
这是否限制预测性能，是本轮要实测的假设，不能从结构描述直接推定。

参考范围为已核实的近期主会论文及其官方代码：

| 文献 | 本轮借鉴的思想 | 本轮的实现区别 |
|---|---|---|
| [Implicit Forecaster，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0e82ef0c89df6a6eff8734ea7e27c42f-Abstract-Conference.html) | 预测阶段值得单独建模，输出具有全局轨迹结构 | 原文预测波的频率/幅值/相位；本轮用历史条件非线性坐标网络，不采用波叠加或固定低秩基函数 |
| [TimePerceiver，NeurIPS 2025](https://arxiv.org/html/2512.22550v1) | 目标时间位置可以作为查询，Decoder 能据此产生预测 | 保留原SADT编码路径，用池化历史条件化坐标网络；D2额外加入未来查询自注意力，不移植原文latent encoder或改变任务 |
| [FreDF，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1457fb1e5d72cdc4ecd88bc10f916095-Abstract-Conference.html) | 未来标签相关性是值得关注的预测问题 | 仅用作设计动机；不引入原文频域目标，本轮损失完全沿用原masked query MSE |

代码级查看：[IFT.py](https://github.com/rakuyorain/Implicit-Forecaster/blob/main/models/IFT.py)、[TimePerceiver.py](https://github.com/efficient-learning-lab/TimePerceiver/blob/main/models/TimePerceiver.py)。
没有安装或堆叠上述完整模型；创新定位是任务适配后的 Decoder 结构候选，成立程度必须由参数控制和泛化结果判断。

## 3. 共同数据流和张量维度

| 张量 | 维度 | 含义 |
|---|---|---|
| curves | `[B,100,4,300]` | 原缓存V/I/Q和归一化采样坐标；采样坐标不改称SOC |
| physical | `[B,100,3]` | 原N1A-V4输入：SOH可用，原CF两维置零 |
| mask | `[B,100]` | 原有效循环掩码 |
| cycle tokens | `[B,100,128]` | 原GlobalConv cycle encoder输出 |
| H | `[B,100,128]` | 四层原Transformer及history norm输出 |
| p | `[B,128]` | 掩码加权历史池化 |
| query positions | `[128]` | 原固定grid，数组位置100至4999 |
| predicted queries | `[B,128]` | encoded SOH，包含anchor加法 |
| full trajectory | `[B,5000]` | 原线性插值结果；计分仅包含有效未来位置100: |

共同表示：

\[
H=\operatorname{Transformer}_{4}(\operatorname{GlobalConv}(X,P)+E_{cycle}),\qquad
p=\frac{\sum_k m_kH_k}{\sum_km_k}.
\]

所有模型输出都保持：\(\hat Y_q=S_{100}+r_q\)。真实SOH解码为 \(0.8+0.2\hat Y\)。
各分支不使用 future label、EOL、battery-specific lifetime 或 held-out domain 作为输入。

## 4. D0：原始 Direct MLP

`Linear(128,256) → GELU → Dropout(0.1) → Linear(256,128)`。

\[
r=W_2\operatorname{Dropout}(\operatorname{GELU}(W_1p+b_1))+b_2.
\]

完全复用原层和原初始化。D0必须复现 N38 A0 四个任务的指标及selected full-model state hash。

## 5. D1：History-Conditioned Implicit Decoder

令未来数组位置为 \(t_q\)，anchor位于数组位置99，实际未来间隔 \(h_q=t_q-99\)。
仅使用固定时间坐标特征：

\[
u_q=h_q/4900,\qquad c_q=[u_q,u_q^2,\log(1+h_q)/\log(4901)].
\]

构建96维共享表示：

\[
v_q=\operatorname{LN}(W_pp+E_t(c_q)),\quad
(\gamma,\beta)=W_{film}p,\quad
x_q=(1+0.1\tanh\gamma)\odot v_q+\beta,
\]
\[
z_q=x_q+F(\operatorname{LN}(x_q)),\qquad r_q=w_o^Tz_q+b_o.
\]

模块：历史投影128→96；时间MLP3→96→96；history FiLM128→192；node FFN96→192→96。
未来节点 `[B,128,96]`，readout96→1在所有时间位置共享。
坐标网络具有连续非线性表达；本轮仍在原128点输出并用原插值计分，不改变评测密度。
不使用固定B-spline、低秩trajectory basis、prototype memory或单调rate积分。

## 6. D2：Joint Trajectory Decoder

与 D1 共享初始 node generator 和 readout，额外在128个未来特征之间使用两层非因果自注意力：

\[
U^{l+1}=U^l+\operatorname{Dropout}(\operatorname{MHA}(\operatorname{LN}(U^l))),
\]
\[
Z^{l+1}=U^{l+1}+\operatorname{Dropout}(F_l(\operatorname{LN}(U^{l+1}))),\qquad r_q=w_o^TZ_q^2+b_o.
\]

每层宽度96、4heads、FFN192。注意力矩阵每层 `[B,4,128,128]`。
输入是由历史与坐标产生的待预测特征，因此未来点间的非因果交互不提供未来观测。
本轮 D2 是确定性联合向量预测，不声称学习了完整概率联合分布，也不承诺改变查询集合后的预测不变。

相对D0：增加输出轴上的显式动态交互。
相对D1：一个未来节点能影响其他节点的预测。
相对既有失败设计：没有低秩轨迹系数解码，没有额外平滑loss；交互发生在完整128个非线性节点上。

## 7. D3：参数匹配增强 MLP

`Linear(128,384) → GELU → Dropout → Linear(384,359) → GELU → Dropout → Linear(359,128)`。
所有权重参与真实forward/backward，不用未使用参数填充预算。
D3与D2 Decoder参数误差要求小于0.5%；D1为更轻的共享函数候选，不声称与D2完全同参数。
旧基类为兼容保留的未使用query/semantic层按total和active两种口径分别报告。

## 8. 固定训练与晋级规则

四个任务：HUST→ISU_ILCC、ISU_ILCC→MATR、RWTH→Stanford_2、MATR→Tongji。
箭头左边为排除的outer fold，右边为不进入训练或选模的source-internal holdout。
训练由其余source domains的原train rows组成；原source-validation选择checkpoint，inner holdout只评选中模型。
不使用outer test进行结构选择。

seed=2024；AdamW lr3e-4、weight decay1e-4；batch32；最多40epochs；patience10；clip1；num_workers0。
CUDA fp16 forward，fp32原masked query MSE；source-validation dataset-macro decoded full-future MAPE选模。
共用encoder/history初始hash以及显式DataLoader generator；保存每epoch样本顺序hash。
最大预算一致，实际早停轮数可以不同；训练时间报告包含训练、原验证和resumable state写盘。

晋级多种子和更多域要求同时：平均相对D0改善≥0.05pp，至少3/4域改善，最差域改善≥−0.25pp；
相对容量控制D3平均改善≥0.03pp、至少3/4域改善。
可对D1/D2最佳机制候选做**一轮**针对性修正，修正前冻结方案并设置对应参数匹配MLP。
全量结果完成后按预先规则决定，不以单域或某个horizon的最好数字替代整体gate。

## 9. 预期优势与风险（训练前假设）

优势：共享坐标网络减少不同未来位置之间参数割裂；联合交互可能表达长期曲线关联；全部仅由同一历史推断。
风险：池化摘要可能不足以驱动连续曲线细节；长远期有效标签稀疏；共享readout可能过度耦合不同时间尺度；
未来节点注意力可能产生平滑或平均化，且增加训练成本。这些只是机制推测，最终以真实预测结果回答。
