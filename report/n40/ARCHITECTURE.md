# N40 结构、张量维度与创新边界

## 1. 固定主路径

曲线为 `[B,100,4,300]`：RAW V/I/Q 加原采样坐标。physical 为 `[B,100,3]`，保留 N1A-V4 的 SOH 输入。坐标轴不新增 SOC 解释。GlobalConv 将每圈映射到 128 维；四层原始 Transformer 输出 `H∈R^{B×100×128}`。

\[
p=\frac{\sum_k m_kH_k}{\sum_k m_k},\qquad r^{(0)}=D_0(p),\qquad Y_{coarse}=S_{100}+r^{(0)}.
\]

`p:[B,128]`，原头 `128→256→128`，`r^(0):[B,128]`。不改 Encoder、历史层、池化、anchor 或 loss；全部仍端到端训练，结构固定不表示冻结权重。

未来 128 点对应原 query_positions，`h_q=position_q−99`。时间特征为：

\[
\tau_q=[h_q/4900,(h_q/4900)^2,\log(1+h_q)/\log4901]\in\mathbb R^3.
\]

128 点插值回原 5000 点轴，用原有效未来点评价。query target 原有 round 规则保持不变。

## 2. 两个已有修正生成器

### Joint 分支：复用 D1R

历史投影、时间嵌入、原 history FiLM 和 node FFN 形成隐式特征；原粗预测与相邻差分组成 preview：

\[
v_q=[r_q^{(0)},r_q^{(0)}-r_{q-1}^{(0)},r_{q+1}^{(0)}-r_q^{(0)}].
\]

端点重复原首/尾值。`U=Implicit(p,τ)+Linear_{3→96}(v)`，维度 `[B,128,96]`。一个宽96、4头、FFN192 的 FutureInteractionBlock 在未来点间传递特征。最后 `Linear96→1` 得到修正 `[B,128]`。

### MLP 分支：复用 D3R

输入 `[p,r^(0)]:[B,256]`，`Linear256→256→243`。其第二层 pre-GELU 特征为 `u_M:[B,243]`。最终 `Linear243→128` 的第 q 行产生第 q 个修正。它直接读取完整粗轨迹，没有再建低秩 basis、固定平滑器或 physics loss。

## 3. Prefix-conditioned route

E4 的路由：

\[
c_q=\tanh(W_pp+W_\tau\tau_q),\quad
(\alpha_q,\beta_q)=\operatorname{softmax}(W_gc_q).
\]

`W_p:128→8`，`W_tau:3→8`，`W_g:8→2`。`c:[B,128,8]`，gate `[B,128,2]`。路由1,082个参数，不读取 dataset ID、future truth、EOL 或目标域标签。E3 以两项全局 learned logits 代替该路由，其他公式相同。

令 `b_J=2α−1,b_M=2β−1`，用各分支的可学习 channel vectors 做有界特征调制：

\[
\widetilde U_q=U_q\odot[1+0.1b_{Jq}\tanh(a_J)]+0.1b_{Jq}\tanh(b_J^{channel}),
\]

\[
\widetilde u_{Mq}=GELU(u_M\odot[1+0.1b_{Mq}\tanh(a_M)]+0.1b_{Mq}\tanh(b_M^{channel})).
\]

Joint 通道96，MLP通道243；channel vectors 合计678参数。Joint 调制发生在 FutureInteractionBlock **前**，MLP调制发生在第二层 **GELU 前**。因此改变 gate 会改变跨点注意力或非线性特征；完整形式无法简化为只对两条固定预测曲线加权。MLP dropout mask 在未来点间共享，保持其原向量 MLP 的 dropout 语义。

\[
\delta_{Jq}=w_J^T FutureBlock(\widetilde U)_q,
\quad\delta_{Mq}=W_{M,q}\widetilde u_{Mq}+b_{M,q},
\]

\[
\widehat Y_q=S_{100}+r_q^{(0)}+\alpha_q\delta_{Jq}+\beta_q\delta_{Mq}.
\]

修正读出层权重和 bias 全零，路由最后一层全零，初始 gate=0.5。所有新增 cells 的初始输出与 E0 逐位相同。路由与特征调制仅使用 prediction loss 学习，没有附加路由熵、负载均衡、domain 或机制损失。

## 4. 参数对照与复用

E1/E2 直接调用 N39 revision factory，沿用 `seed+3939`，首轮严格复现其 selected state。E3/E4 抽取同一初始化的 N39 joint/MLP components，粗预测头只注册一次。新增路由使用独立、可复核的 RNG，恢复全局训练 RNG 与 DataLoader RNG。

E5 为参数匹配单分支 correction：`[p,r^(0)] 256→384→433→128`，zero readout。E3/E4/E5 Decoder 参数分别385,724/386,804/386,865。参数差均小于0.5%；没有 dummy padding。不同模型 dropout 消耗不同，不能声称后续 optimization dynamics 逐位一致。

## 5. 相对 N39 的新增部分

1. 原来每次只运行一种修正，改为在同一粗轨迹上联合训练两个异质修正生成器。
2. 路由随 battery prefix 和 horizon 变化，不使用人工 dataset 分组。
3. gate 在未来点交互和非线性计算之前参与特征生成，同时权重修正输出。
4. 静态双分支及等容量单分支为强控制；gate 的训练后行为完整保留。

这是可检验的结构变化。若动态路由无法胜过 E3/E5 或最强 N39 Decoder，不构成独立预测增益或论文创新证据。

## 6. 原论文核对

[Moirai-MoE（ICML 2025）](https://proceedings.mlr.press/v267/liu25an.html) 让 token 表征决定专家分配，避免人工数据分组；其[原论文](https://arxiv.org/html/2410.10469v1) 研究基于预训练 token 聚类的路由和 load-balancing。N40 借鉴数据条件专家选择，但没有增加预训练、聚类或路由辅助 loss。

[Time-MoE（ICLR 2025）](https://github.com/Time-MoE/Time-MoE) 使用稀疏专家与共享专家；[官方模型实现](https://github.com/Time-MoE/Time-MoE/blob/main/time_moe/models/modeling_time_moe.py) 的 TimeMoeSparseExpertsLayer 包含 softmax/top-k 和共享专家 gate。N40 保留总是执行的粗预测，并以 prefix/time 条件修正；两分支都实际运行，不能借用稀疏 MoE 的计算节省结论。

这些文献支持尝试条件化计算的动机，不能证明 N40 有效。它们的基础模型、预训练规模、目标与本实验不同。

## 7. 数据流

```mermaid
flowchart LR
    X[RAW V/I/Q + SOH 前100圈] --> E[原 GlobalConv + 四层 Transformer]
    E --> P[masked mean p: B×128]
    P --> C[原 D0 coarse: B×128]
    P --> R[Prefix route: B×128×2]
    T[固定未来坐标: 128×3] --> R
    P --> J[隐式节点 + coarse preview: B×128×96]
    C --> J
    T --> J
    P --> M[MLP pre-GELU: B×243]
    C --> M
    R --> FJ[Gate-conditioned FiLM]
    J --> FJ
    FJ --> A[未来点交互 + zero readout]
    R --> FM[Gate-conditioned FiLM + GELU]
    M --> FM
    FM --> W[逐点 readout]
    A --> Y[coarse + gated corrections + SOH100]
    W --> Y
    R --> Y
    C --> Y
```

可编辑结构图另见 `architecture.drawio`。本机无 draw.io CLI，Markdown 使用 Mermaid 展示，不声称完成原生 PNG 导出。
