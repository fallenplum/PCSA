# 本轮模型实现、数值核验与合成资源测量

该文件描述实现与合成验收，不是正式训练结果。冻结前最终模型源码 SHA256 为 `1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158`。没有使用真实电池输入或标签作调试；累计实际合成 AdamW 更新为 **4**（初版 2、最终版 2），其余测试和计时只做前向／反向，没有优化器更新。

## 同一输入，明确两层坐标

输入始终为前 100 条 provided records 的 RAW `[B,100,2,3,150]`、point mask `[B,100,2,150]`、SOH 与 soh mask `[B,100]`。不接收任何未来 VIQ、未来有效长度、EOL 或测试标签。

每个相位的 150 个存储点切成 15 个 10 点 patch。共同投影的每个 patch 输入为 30 项 VIQ 数值与 10 项点 mask；无效数值先用 `where(mask, RAW, 0)` 屏蔽，NaN 不进入运算，mask 本身仍是合法观测支持。投影为 64 维，加固定位置编码与相位 embedding。这些 patch 是存储位置区间，不称真实 SOC 或电化学阶段。

- FlatMamba：分别按有效 patch 池化两个相位，再融合可观测 SOH、soh mask、两相 coverage 与合法 metadata 槽，送入两层跨记录 Mamba2。
- HierMamba：共同 patch 投影后，每个相位先用一层局部 Mamba2，再相同池化／融合，送入两层跨记录 Mamba2。
- HierGRU：共同前端与池化规则相同，用一层相位 GRU 和两层跨记录 GRU 替换对应 mixer。

所有记录 mask 都用于池化与输出屏蔽。缺失位置本身仍是已知 provided slot，其位置及缺失模式可作为上下文；不把缺失 RAW 冒充真实电信号。A 预算内部将 M 槽强制置零；B 才消费已知计划字段。A 的 metadata 输入列因置零而无有效自由度，名义参数相同不代表有效容量完全相同。

## Mamba2 的实现身份

每个 Mamba2 primitive 为 d_model64、expand2、inner128、state16、headdim16（8 heads）、单 B/C group、causal depthwise k4、输入选择性 Δ/B/C、D skip、先 SiLU z 门控再 RMSNorm(eps1e-5)、输出投影。公式与已安装官方 2.3.2.post1 的对应受限配置一致；未实现 partial-SSM MLP、张量并行或增量缓存。

本轮采用纯 PyTorch 的**密集因果 SSD 展开**。它在长度 L 上显式构造因果核，时间／存储带有 O(L²) 项，不是官方 fused／chunked 线性 scan，也不能据此声称官方 Mamba 的速度或显存优势。scan 运算在 AMP 内显式禁用 autocast，累积 FP32；合成 FP64 参考保留 FP64。

来源与许可背景为 [官方 Mamba2](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2.py)，官方包源码 SHA256 为 `605e4439ff0baec8d8acaf4a191d9f0570eea9900065a065909124c472b08707`。参数名称及顺序保留以允许同权重对照，不能把后续官方 main 分支字节当作本次已核验安装版本。

## Direct 与 Flow 的精确匹配内容

同一 encoder 的 Direct／Flow 有完全相同 state_dict、参数数量、参数初值和 context/readout 网络，仅改变是否传播 pooled 64 维状态 `z100`。这个 pooled 状态不是 Mamba2 的 16 维内部 SSD 状态或缓存，不称已反解出 LLI/LAM。

共同 context 网络由 `z100,m` 输出固定每电池的 rate 和 drift：`rate=−softplus(a)−1e−4`。两者均实际进入 readout；Direct 消费它们作为普通上下文，Flow 另用它们作固定 affine latent flow。没有用不参与前向的参数补容量。时间为 `tau=(provided_query−100)/1000`，尺度事前固定，不依赖该电池寿命或未来有效长度。

Flow 为 `z(tau)=exp(rate*tau)*z100+expm1(rate*tau)/rate*drift`，rate／drift 和指数运算保持 FP32。只有**保持同一初始 context 参数**时，latent 传播有半群组合性质；若从中间状态重新预测参数，不能沿用该结论。Direct 使用 `z_current=z100`，形成普通连续 query 条件读出。

两者输出为 `own_anchor+g(z_current,rate,drift,tau,m)−g(z100,rate,drift,0,m)`。g 的最后权重零初始化，初始恰为 anchor；最后常数 bias 会永久抵消，因此未注册该无效参数。query=100 时显式按定义令新增残差为零。g 显式接收 tau，故没有 SOH 输出半群、单调性或有界性主张。未知 M 的 A 只能称前缀条件的 autonomous flow；B 的固定已知计划才可称条件控制。

## 数值验收的实际范围

模型合成测试为 **21 PASS、0 FAIL、0 SKIP**：密集 SSD 对逐步 FP64 参考的前向／梯度、完整 block 因果性、CPU/CUDA 前向和参数梯度、7 臂完整输入形状、Direct/Flow 相同初值、初始化不改变父 RNG、缺失值任意扰动不影响输出、已观察值确实影响输出、M_A 置零、M3 适配、严格 anchor、非零读出后的 query-grid 一致性、固定 flow 半群与梯度路径。

另在既有 WSL 官方环境（torch2.8.0+cu126、mamba-ssm2.3.2.post1）做 3 个完整同权重 block 对照：L13 非融合、L100 非融合、L100 融合。全部通过事前容差：forward atol3e−4/rtol3e−3，梯度 atol5e−5/rtol0.03；实测最大 forward 差为 **1.69888e−4**，input-gradient 差 **1.10624e−7**，参数-gradient 差 **8.05362e−7**。这是有限合成配置的数值近似匹配，**不是逐位相等或所有输入上的相同误差保证**。该官方对照脚本显式关闭 matmul/cudnn 两项 TF32，但未显式调用 `set_float32_matmul_precision('highest')`，也不声称全局开关控制了 Triton 内部所有精度策略；原对照容差不变。首次 backward JIT 因缺 stdlib.h 失败，随后只复用旧 M0 本地解包头文件和 CC wrapper，没有安装或升级系统。

## 冻结前数值政策修订

准备期在固定 source-train 小样本 index0 做 CPU/CUDA encoder 反算时，GRU 在默认 cuDNN TF32 政策下最大绝对差约 3.08e−4，未通过事前 atol/rtol=1e−4；同次 Mamba 约为 3.58e−7。关闭 cuDNN TF32 后，同一固定检查中的 GRU 差异均不超过 2.38e−7。该变化来自准备期数值一致性检查，没有读取验证／测试性能、改变容差、架构或科学候选。

最终 runner 统一固定 `torch.backends.cuda.matmul.allow_tf32=False`、`torch.backends.cudnn.allow_tf32=False`、`torch.set_float32_matmul_precision('highest')`；训练仍为 BF16 projection/卷积、FP32 scan/flow，评估 FP32。以下完整 B32 profile 在这个最终政策下重新测量，**新增优化器更新为 0，累计合成更新仍为 4**。此前的零输出初始化后学习检查没有重复，旧测量及其政策边界在本地保留；不能把此前四步写成在最终数值政策下新做的四步学习复验。

## B32 合成资源测量

Windows torch2.4.1+cu121、RTX4060 Laptop 8GiB，采用上述最终 TF32-off/highest 政策，BF16 projection／卷积与 FP32 scan／flow。每项 2 次 warm-up、5 次 forward+backward 计时；为让上游梯度计算实际发生，计时使用固定非零读出权重，没有优化器更新或真实数据。参数量为 M2 结构，A/B 名义相同。

| 结构／头 | 注册参数 | B32 前向＋反向中位数 ms | 峰 allocated MiB | 主要矩阵／卷积前向 FLOPs，B32 |
| --- | ---: | ---: | ---: | ---: |
| FlatMamba／Direct | 106160 | 36.6727 | 181.72 | 1.29548e9 |
| HierMamba／Direct | 134376 | 73.1758 | 848.93 | 7.06777e9 |
| HierMamba／Flow | 134376 | 78.7425 | 848.93 | 7.06777e9 |
| HierGRU／Direct | 124992 | 25.9329 | 511.25 | 5.78855e9 |
| HierGRU／Flow | 124992 | 22.9768 | 511.25 | 5.78855e9 |

计时样本少且受 kernel warm-up、时钟和系统状态影响，Direct／Flow 的不同中位数不代表额外 flow 必然更快。该峰值不含正式 optimizer state／checkpoint 写盘，正式训练实际 wall 与显存应以正式 receipt 为准。

FLOPs 按每个 MAC 两次浮点运算，覆盖 linear、实际 padding 输出长度 L+3 的 depthwise convolution、密集 SSD 的 B/C 与状态读出矩阵乘，或 GRU 全部 input/hidden gates。未计逐元素、激活、归一化、池化和 flow 指数；不是完整硬件工作精确计数。PyTorch profiler 的 GRU/cuDNN 运算有漏计，不能拿其约 0.78G covered FLOPs 与 Mamba 的约7.04G直接比较；解析口径已另补齐，两类数字同时保存。

前一版已记录的两次实际合成 AdamW 更新中，context/front 梯度第一步均为零（零输出初始化的预期），第二步均为有限非零。累计 4 次只来自最终数值政策固定前、初始化修正前后各2次合成验证，不占正式训练单元；本次政策对齐仅重测前向／反向，不增加或冒认这些学习更新。未设置永久冻结、任意小残差上限或输出 clipping。

公开数值凭证：[参考核验](../../results/battery_mamba_prefix_future_v1/MAMBA2_REFERENCE_VERIFICATION.json)、[资源与调试记账](../../results/battery_mamba_prefix_future_v1/SYNTHETIC_MODEL_PROFILE.json)。优势是参数匹配和数学／实现边界可核验；风险是纯 PyTorch 密集后端与官方融合速度不同、GRU 总参数略少、A/B 有效 metadata 自由度不同、仍未产生正式模型有效性的结果。
