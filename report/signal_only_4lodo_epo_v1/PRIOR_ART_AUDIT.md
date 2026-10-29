# EPO 候选的原始文献、实现与创新边界核对

核对日期：2026-10-30。证据基点：`6bf3ba4af31bea710eb42068e5286a00665486a3`。本文件记录定向先例核查，不是训练结果，也不是穷尽性新颖性证明。

## 核查范围与访问限制

核查顺序为原论文、作者实现、与本任务的信息和预测对象逐项比较。已访问的官方 HTML 全文与作者文件才支持下面的结构描述；没有运行作者实验，不声称重现其性能。Google Search URL 已尝试，但本工具无法访问该 URL；使用可用搜索定位后，回到 arXiv、PMLR、出版方或大学存档及作者 GitHub 核实。该限制不等于完成了 Google 全库搜索。出版方 DOI 重定向一度不可访问，电池签名工作以出版方可检索正文、大学存档和作者代码交叉核验。没有下载新电池数据。

本轮可核对内容主要来自官方 HTML 和作者源码，不把图表的未读细节当作证据。

## 已核实的近邻

| 工作 | 实际证据 | 与 EPO 接近之处 | 本轮不能借用的结论 |
|---|---|---|---|
| Mamba-2 / SSD，ICML 2024 | [PMLR 论文](https://proceedings.mlr.press/v235/dao24a.html)；[官方 `mamba2_simple.py`](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba2_simple.py)，blob `77a6af28e9f4630c482aa2c108c74f5d1dad1040` | 选择性状态空间、分 head 标量衰减、输入相关 B/C、卷积和 gated norm；本轮跨记录层与普通局部控制的来源 | EPO 的小块矩阵指数没有使用官方 fused SSD 核，不能继承其速度成绩；标准多层 Mamba 不能简单说成“不懂顺序” |
| Neural RDE，ICML 2021 | [PMLR 论文](https://proceedings.mlr.press/v139/morrill21b.html)；[作者 `rdeint.py`](https://github.com/jambo6/neuralRDEs/blob/master/ncdes/rdeint.py)，blob `9e83060320964a6547339e3a79340dda1972031a`；[`model.py`](https://github.com/jambo6/neuralRDEs/blob/master/ncdes/model.py)，blob `92cdbdd25a9b5e65211e83d54dc2710a86d472cf` | 局部 log-signature 驱动隐状态，初始值支路保留平移相关信息。作者实现用状态依赖向量场与 log-signature 相乘后积分 | “用路径签名驱动隐状态”已经存在。EPO 采用输入决定的仿射小块算子，而非复现一般神经 RDE；不能称完整非线性 RDE 的精确解 |
| Log Neural CDEs，ICML 2024 | [PMLR论文](https://proceedings.mlr.press/v235/walker24a.html)；[官方全文v3](https://arxiv.org/html/2402.18512v3)；[作者 `LogNeuralCDEs.py`](https://github.com/Benjamin-Walker/log-neural-cdes/blob/main/models/LogNeuralCDEs.py)，blob `06931021ec2a3f64e4435ecb88e9933a6f0c7d7c` | 同一向量场的迭代 Lie brackets 与 log-signature 结合，作者代码用 JVP 构造二阶 bracket | “一阶和二阶项使用同一生成元的对易子”本身已有直接先例；EPO 是线性、小块、耗散仿射积分的具体约束版本，不能把 log-ODE 经典规则改名为新理论 |
| SLiCEs，NeurIPS 2025 | [官方全文v2](https://arxiv.org/html/2505.17761v2)；[作者 `slcde.py`](https://github.com/Benjamin-Walker/structured-linear-cdes/blob/main/models/slcde.py)，blob `bd0ce7d02d0f7399a90c1ddb96f64574c2531bef` | 已有结构化 block-diagonal 输入相关线性 CDE、矩阵状态与并行计算，并讨论 log-ODE 扩展 | “小块非对角线性状态＋可结合扫描”不是空白；其表达能力定理不能直接移植给固定4维、耗散约束的EPO |
| Path Development Network，TMLR 2024，初稿2022 | [官方摘要](https://arxiv.org/abs/2204.00740v2)；[作者 `development/nn.py`](https://github.com/PDevNet/DevNet/blob/main/development/nn.py)，blob `b45df5427a8dddf5d6640e7071ea9cf4c1d0145c`；[`so.py`](https://github.com/PDevNet/DevNet/blob/main/development/so.py)，blob `0dd7f081f3dcbebe8f62cc2e930a9ad11038a3e4` | 路径增量通过可学习 Lie 代数映射及矩阵指数驱动递推；源码已有反对称正交群参数化和矩阵乘积 | “路径增量→反对称生成元→矩阵指数”“Lie群保证范数”也不是单独创新；EPO的额外候选是二阶受约束传播与同一步耦合耗散写入的任务价值 |
| LogSig-SSM，2026-10 | [官方全文v1](https://arxiv.org/html/2610.05051v1)；[作者 `mamba_classification.py`](https://github.com/felix-oury/LogSigSSM/blob/main/running_mamba/mamba_classification.py)，blob `8dbe06db87d314f9fee63c7c1a221cad7f165d23` | 多尺度窗口log-signature压缩成token后接普通选择性Mamba；源码保留普通selective scan | B1属于已有方法组合家族，不能宣称首次signature token+Mamba。作者仓库称NeurIPS2026，但本次未核对官方录用页，按预印本文献处理，不继承其速度或性能 |
| Deep Selective SSM 理论，NeurIPS 2024 | [官方全文 v4](https://arxiv.org/html/2402.19047v4)；[作者 `linear_cde.py`](https://github.com/Benjamin-Walker/selective-ssms-and-linear-cdes/blob/main/linear_cde.py)，blob `aeea5054792b919ccfac8156e05cf766fb0835e2` | 选择性递推与线性 CDE、signature 和通道交互的关系已经形式化；作者实现具有矩阵向量场 A 和加性 B | “首次把 Mamba 与路径签名联系起来”不成立；理论表达能力不能代替电池任务必要性实验 |
| Ibraheem 等，Applied Energy 352 (2023), 121974 | [大学论文记录](https://strathprints.strath.ac.uk/86945/)；[DOI](https://doi.org/10.1016/j.apenergy.2023.121974)；[作者仓库](https://github.com/Rasheed19/signature-project)，README blob `c6accfa2b209804dbf8b9c26d0442b8d52fb8320`，processor blob `e81d52aeedeb6e3b0fd45a39059ea4d10a7cffdd` | 前 100 次记录的恒流放电电压 signature 已用于早期退化轨迹预测；特征预测关键点后重建曲线。源码先对训练特征 fit 预处理，再 transform 测试 | “电池 + signature”“前 100 预测全曲线”不是本轮新颖点。其单类电池、观测量、筛选、关键点与样条任务不同，不能抄其 EOL MAPE 作同协议基线 |
| SambaMixer | [官方全文](https://arxiv.org/html/2411.00233v1)，相关 DOI [IEEE Access](https://doi.org/10.1109/ACCESS.2024.3524321) | 已讨论重采样、采样时间与循环间时间编码及 token/channel Mamba mixing | 输入含当次放电 I/V/温度/采样时间，预测当次 SOH；不是本轮严格 VIQ-only K100→未来全轨迹，不能挪用其成绩 |
| TIDES，2026 预印本 | [官方摘要 v3](https://arxiv.org/abs/2605.09742v3) 与 [官方全文](https://arxiv.org/html/2605.09742v3)；[作者 `tides.py`](https://github.com/TaylanSoydan/TIDES/blob/main/tides/tides.py)，blob `8199107ee256d43a7ec82136422658b2954941ed` | 已把真实时间间隔与输入依赖的选择机制分开；默认固定时间步缩放、动态实部衰减及 B/C | EPO 的 μ 是归一化 VIQ 路径长度，不是时间；没有时间观测就不能声称恢复 TIDES 的物理时间一致性。本次仅确认预印本，未确认正式录用 |
| Fujii / Yamakita，Mamba-3 + NPLR，2026 预印本 | [官方摘要 v2](https://arxiv.org/abs/2609.28273v2) 与 [官方全文](https://arxiv.org/html/2609.28273v2) | 输入相关 rank-one 反射叠加 Mamba-3 对角扫描转移，保留原注入与 RoPE；已有非交换状态转移和 chunk 计算 | “首次非对角/非交换 Mamba”不成立。没有找到并核验该扩展的独立作者实现，不能冒称复现；该文群运算与 shell-game 结果不是电池证据 |
| KalMamba，2024 | [官方全文](https://arxiv.org/html/2406.15131v1) | Mamba 生成局部线性高斯动力学参数，关联扫描实现滤波/平滑；世界模型与 Mamba 已有结合 | 本轮是确定性监督预测，没有概率后验、观测噪声模型、控制或 RL；不能借“世界模型”给 EPO 增加未实现机制 |

TIDES 的初稿为 2026-05-10、所核官方全文 v3 为 2026-10-14；非交换 Mamba-3 初稿为 2026-09-23、所核 v2 为 2026-09-26。二者确实存在且标题、编号与任务书相符；它们的预印本身份应保留。作者代码文件以返回的 blob SHA 标识本次读到的内容，默认分支今后可能变化。

## 与旧 PCSA 路线的实质区别

旧 pooled Flow 只作为共享预测函数；本轮不把它写成新贡献。旧 QSR、SSMCarry、参考调制、来源内 Ridge/Flow 的得分也不能直接作为严格四 LODO 的主对照。输入、source 池、标签支持、单位或真实 SOH 截距只要不同，就必须分表。

本轮待检验的位置只有：**VIQ 路径增量/面积直接约束循环内状态传播，并与耗散写入同一步积分**。它与“把面积拼进 MLP/Mamba”的区别由 B3 对 B1/B4 检验；与“只改为稳定写入/长度时钟”的区别由 B2 提供描述。B2 少 72 个活跃生成元参数，不能包装成完全等容量的因果证明。新补查的Log-NCDE、SLiCE与Path Development工作进一步缩小新颖空间：结构可以作为待验证领域迁移假设，但目前不足以支持独立的新数学框架主张。

## 可以和不可以写的主张

可以事前写：我们研究一个有界局部状态的小块路径算子；检验二阶有向面积进入传播是否带来同信息、source 选模下的独立收益；精确区分同折线加点、删点与真实工况变化。

现阶段不能写：首个电池 signature-Mamba、首个非交换 SSM、反解真实 LLI/LAM、跨域不变物理退化状态、对任意采样/未来工况不变，或已达到 CCF B/A 接受标准。即使 B3 最后胜出，有限、已历史暴露的困难域也不提供这些保证。

## 优势、风险与置信度

优势是创新候选落实在可替换的算子和必要对照上，容易被证伪。风险是 NRDE、Log-NCDE、SLiCE、Path Development 与非交换 SSM 的先例距离很近；经典 BCH、反对称指数、仿射组合和范数估计本身均不足以构成新理论贡献。几何扰动是不是主要跨域失败来源仍没有确证。文献身份与本次读到的源码内容置信度为高；领域联合结构是否具有足够方法新颖性为低，需完整差异论证和独立实验；电池实际增益及机制解释在正式结果前为未定。
