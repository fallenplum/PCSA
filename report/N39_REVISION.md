# N39 唯一一轮针对性结构优化

## 1. 初轮事实与选择

四域 seed2024 初轮16次训练已完成。平均MAPE：D0 3.195019%、D1 3.460186%、D2 4.005326%、D3 2.969296%。
D1是两个机制候选中的较好者，但整体弱于原SADT；D2在ISU_ILCC出现3.105800pp负迁移。
D3是当前最佳预测头，3/4域改善，说明容量/MLP结构是必须保留的解释。
按初轮冻结条款，仅对最佳机制候选D1做一轮修改，不修改初轮配置或结果。

## 2. D1R：粗轨迹条件化联合隐式细化

原SADT head仍输出 \(r^{coarse}=D_0(p)\in\mathbb R^{B\times128}\)。
为每个未来点构建由预测值形成的preview：

\[
v_q=[r_q^{coarse},r_q^{coarse}-r_{q-1}^{coarse},r_{q+1}^{coarse}-r_q^{coarse}],
\]

边界使用复制值，preview不含任何真实future SOH。
保留D1的历史条件坐标node generator，加入3→96 preview投影，再用**一层**96维、4head未来自注意力和192维FFN细化：

\[
U_q=f_{implicit}(p,h_q)+W_vv_q,\qquad
Z=\operatorname{FutureInteraction}(U),\qquad
\hat Y_q=S_{100}+D_0(p)_q+W_\delta Z_q.
\]

`W_delta`及bias全零初始化，初始推理预测逐元素严格等于D0。
全部原模型和新增分支从同seed初始化进行端到端训练；没有从selected D0 checkpoint继续训练，没有额外优化轮数。
相对初轮D1，重点解决“由共享函数完全替换原全局曲线生成”的问题；相对D2，减少交互层数并以已有全局预测限定细化语义。
优势是保留原函数、未来节点由完整粗预测条件化；风险是残差路径仍可能增加优化噪声或过拟合。

## 3. D3R：匹配容量控制

使用完全相同的D0 coarse head与零初始化原则。
输入 `[p, r_coarse] [B,256]`，correction MLP为256→256→243→128。
它也获得粗预测信息，没有显式坐标共享函数或未来token attention。
两者Decoder参数误差小于0.5%，全部参数参与计算。

## 4. 创新与结论边界

该结构没有复用B4/B5的低秩基函数，也没有采用N31的平滑惩罚。
零初始化保留baseline是一种工程选择；独立创新证据要求D1R稳定超过D0及D3R。
初轮更强的D3也继续保留为额外参照。只降低训练/validation loss不足以证明unseen-domain预测增益。
结果和是否晋级以最终报告为准。至此架构修改预算用完，后续只允许冻结方案的种子/域确认。
