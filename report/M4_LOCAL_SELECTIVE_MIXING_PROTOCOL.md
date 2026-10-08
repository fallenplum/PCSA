# M4.0 — Local Selective Mixing Mechanism Audit

**本文件为训练前协议；结果未产生时不构成实验完成证明。**

V2完整性修正：V1补偿MLP初始化调用全局manual_seed，只恢复CPU而改变CUDA dropout RNG。V1结果完整保留但排除；改为独立CPU Generator，CPU初始权重/结构/门槛/120预算不变，正式训练全部重跑。最终预检增加CUDA RNG共享核验，30种模型×seed初始state与V1逐字节相同。修正由源码/RNG审计触发，没有根据性能选择。

## 研究问题与来源边界

用户本轮授权研究非递推局部结构，停止新的 Horizon Correction。原 M0 任务书用于沿用数据、输入、训练公平性和泄漏边界；其中“仅执行 M0”的阶段限制已由后续明确的 M1–M4 用户请求替代。M3 父提交 `f5f96e609ffeff9d7ad7aeed77d19c2410eeb1f2`；旧报告、源码和结果只读。

由已安装官方 Mamba2 单步公式及 M1 reset 实现推导：每周期状态重置时，当前输出为

`y[h,p] = x[h,p] * (D[h] + softplus(dt[h]+bias[h]) * sum_n B[n]*C[n])`。

局部卷积可使 x/B/C 依赖最近4周期；四层最多13周期感受野。Δ 来自当前 token，跨周期 A 状态 carry 不参与；16个 A_log 参数冻结。此推导解释研究对象，不证明上述机制具有预测收益。

来源：[官方 Mamba2](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)、[官方 SSD kernel](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/ssd_combined.py)、[SSD 论文](https://arxiv.org/abs/2405.21060)。实际安装源码哈希由预检记录，网页 main 分支不被视为锁定版本。

## 第一性原理与三种审计视角

模型视角：重新训练隔离跨周期局部混合、输入依赖乘积与动态系数，并把其他通路保持一致。统计视角：检查三种子、四配置、source-domain 风险、时距与去重物理电池，重复电池不是独立样本。工程视角：官方 kernel、每个训练参数的梯度、共享初始化和 batch 顺序、完整恢复状态及文件哈希。

## 对照与预算

`L/B/D` 的1表示局部k4卷积、输入依赖B*C、输入依赖softplus Δ；0表示对应移除及容量补偿。8种全因子组合覆盖主效应、三个二阶交互和一个三阶交互。

|组件|保留|移除后的匹配对照|
|---|---|---|
|Local|原k4因果depthwise卷积+SiLU|k1 pointwise+128→4→128 token SiLU MLP|
|B/C|原128个B/C投影和卷积坐标及内积|单个可学习静态gain+128→66→128 token SiLU MLP；删除原B/C输入参数|
|Δ|原4个dt投影和softplus bias|可学习固定softplus bias+128→2→128 token SiLU MLP；删除dt输入参数|

补偿均在原out_proj之后相加，无bias、无额外历史、标准随机初始化。隐藏宽度仅按参数代数确定，未读取M4标签或结果。容量误差上限1%，实际计数在预检公开；不得用无作用参数伪造匹配。

另外两个对照保留完整投影参数：BC_ADD使用`sum(silu(B)+silu(C))/sqrt128`，移除B*C双线性交互；DELTA_SIGMOID仅将softplus改为sigmoid。sigmoid仍是动态输入门控，不能称为完全移除动态选择。

10模型×4配置×3种子（2024/42/3407）=120次从头训练；历史B0/M1仅背景，完整模型也重新训练。没有post-hoc删层、额外pretrain/restart、趋势修正、架构候选选择。

所有variant仍用官方SSD scan，并传每周期不同seq_idx；B/C静态/普通变换通过等价的首坐标非零向量进入同kernel，其余为参数-free零坐标。保留原encoder、SOH100单次anchor、位置、masked pooling、Direct Head、query128插值5000。数据与M1 lineage必须完全相同，仅source-train/validation。

AdamW3e-4/wd1e-4、batch32、clip1、40epochs/patience10；AMP FP16前向，FP32 loss和验证；初始GradScaler32768（依据前轮数值恢复经验，训练前统一固定）。梯度溢出在同batch降低scale、恢复CPU/CUDA RNG重试，最多8次，禁止跳过batch；不有限loss直接fail。

## 训前门槛与解释

5个完整模型配对：Local vs pointwise、B/C vs静态、B/C vs普通变换、Δ vs固定、Δ vs sigmoid。另独立报告7个全因子效应，不把主效应与完整模型条件效应混为一谈。二阶交互为off-diagonal error和减diagonal error和，正值表示组合的协同降误差。

每项研发门槛：mean gain≥0.03pp；4/4配置平均gain>0；≥9/12正配对；≥2/3正seed均值；≥50%去重物理电池gain>0；最大配置回退≤0；最大source域平均回退≤0.15pp。阈值基于已有0.03pp资源幅度，四配置一致性与电池覆盖是本轮更严格的开发审计要求，不是显著性或等效性检验。

同一电池先平均seed，再平均其所在配置；公开56独立ID、191配置出现，不能宣称191节独立电池。时距沿用h50/h100/h200/h400/long定义及有效长度覆盖。未过门槛只能说“当前协议未支持”，不证明普遍无效。多项对比、已复用validation与checkpoint selection都限制泛化解释。

## 优势

全因子重新训练、同输入与解码、实际参与前向的容量补偿、官方scan、三种子、完整配对/交互与逐电池风险，可区分单组件和上下文依赖。

## 劣势（风险）与置信度

容量补偿改变函数类，无法保证同有效自由度；k1/k4算子实现不同；BC_ADD非线性尺度不完全相同；sigmoid与softplus输出范围不同。静态控制比较的是选择性放置与普通token容量分配，不能证明每个原始参数的因果必要性。

执行和机制实现的置信度由预检决定；收益在训练前为UNKNOWN。即使过门槛，仍仅为开发集证据：三个优化种子不增加物理电池样本量，不能外推outer LODO、Na/Zn或电化学真值。

## 完成与停止边界

要求120个COMPLETE、selected权重哈希、真实exit0、最优epoch与per-battery指标复算、共享初始化/顺序核验及源码/数据身份审计。运行中仅PARTIAL；smoke为SMOKE_ONLY无COMPLETE。完成后推送PCSA对应分支。

本审计不设计新的电池专属模块或Horizon Correction。支持项可为后续另行冻结的实验提供依据；无稳定支持则停止该组件的机制创新主张。

## 拓展思考 / 你可能想知道

非递推路径的收益可能来自局部信息与选择性重标定的交互，也可能由普通token网络解释。全因子结果能区分这些具体对照的相对收益，无法仅凭参数相同消除所有函数类差异。
