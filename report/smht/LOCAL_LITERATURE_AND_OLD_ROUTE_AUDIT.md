# SMHT 本地文献复核与旧路线对齐

日期：2026-10-17（Asia/Shanghai）。本次新提案以 `01439623d7a1065cfbcce8bb04c6bf8fcff9fe63` 为父实现；N46 的 STOP_PRIMARY 和原始执行身份保持原样。

## 本轮明确检验的问题

SMHT 属于**观测 SOH 历史到真实未来 SOH 的共享直接预测**。网络由源训练电池的合法未来标签监督；部署时输入仅有标准化 SOH[100] 与原 encoded SOH[100]，并加 SOH100 一次。它不在测试电池上拟合历史响应，不做共享预测器残差到未来残差的解析迁移，也不检验 RAW 给定 SOH 后的条件增量。后两项仍是不同研究问题。

从源训练电池迁移到未见域的条件映射可转移性仍是待检验假设，不是由层次插值推导出的保证。源标签覆盖代理只用于事前固定正则，不能推断目标电池的寿命、未来掩码或后验置信度；缺失/删失与目标有关时，本方案不保证恢复全体未来的无偏条件均值。支持不足处的预测依赖归纳偏置，不能当作新增真实监督。

## 原论文与官方代码的实际核验范围

### FreDF

重新打开作者 [v2 原文](https://arxiv.org/html/2402.02399v2) 的 §3.1–3.3。Theorem 3.1 比较的是特定相关 NLL 与所讨论的直接目标；不能扩大为标签相关必然使一般平方误差的总体条件均值估计有偏。Theorem 3.3 带有平稳与渐近条件。Eq.3 使用变换后 L1，不能用 Parseval 等价的完整正交 L2 代替它解释新信息。

重新读取 [官方固定版本训练源码](https://github.com/Master-PLC/FreDF/blob/ff7c571b247e714ecfcd3d4f8457af58bd1a858d/exp/exp_long_term_forecasting.py)。该文件的 AMP 分支和分支外均存在更新调用，且 epoch 循环会计算 test loss；这里只记录所审代码路径，不推断论文全部实验执行情况。本项目不复制其 runner。独立实现使用 FP32、每 batch 单次更新、source-validation 选模，不构造 outer loader。S0 不加入 FreDF 损失；若获准进入 S1，再按提案审查局部完整有效块的对照。

### N-HiTS

重新打开 [作者 v6 原文 §3](https://arxiv.org/html/2201.12886v6) 并读取 [官方固定版本的 IdentityBasis 与 NHITSBlock](https://github.com/cchallu/n-hits/blob/d882ee60b34c0ab6b67b31001f735b181a9efb93/src/models/nhits/nhits.py)。其设计包含输入多速率采样、分层插值与块间残差。源码区分 backcast/forecast 系数并通过插值恢复预测长度，输入池化使用向上取整。

SMHT 仅借鉴输出分辨率组织，不是完整 N-HiTS。这里固定原物理周期节点并保留全 128 自由度；完整层次与 flat 的函数空间相同。初始化通过确定性坐标变换对齐，后续 Adam/weight decay 不具坐标不变性。未来若检验 N-HiTS 小型适配，必须独立披露配置与监督条件，不能继承原论文分数。

### WaveletMixer

本轮重新打开 [AAAI 官方页面及摘要](https://ojs.aaai.org/index.php/AAAI/article/view/34434)，核对其多层、多分辨率、多阶段预测和局部/全局误差调整定位。**本轮没有重读 PDF 全文或审读其完整官方实现**；随附文档中更早的阅读全文陈述不能冒充本轮新完成的操作。

独立实现的有效相邻块均值差直接由本次规格定义，不能称为对 WaveletMixer 的完整复现或论文已有 mask 策略的实现。

## 与旧研究的实质区别

| 旧路线及已读本地证据 | 旧问题/限制 | SMHT 的改动及仍待证明之处 |
| --- | --- | --- |
| N5、N5R、N5P、N6；`report/N5*_DECISION.md`、`report/N6_DECISION.md`、`scripts/run_n6_factorized_decoder.py` | 曾研究标签几何、寿命归一化、形状因子和对直接支路的残差；N5 有完整节点有效性合同失败，N6 为混合结果 | 不预测寿命或使用 EOL 归一化；保留每个真实有效点与固定物理节点，主任务改为 SOH-only 直接监督。表示可逆不等于效果更好。 |
| SAED；`report/SAED0_ARCHITECTURE_REPORT.md` | 对 RAW 采用同电池首五圈参考/相对编码，并与源全局参考对照；特异性未获支持 | 不读取 RAW 或参考曲线，不对未观测潜变量命名电化学机制。 |
| N34；`report/N34_REPAIRED_DECISION.md` | 已有 spline、平滑和时间/ODE 等容量控制，未晋级机制 | 不能把节点插值本身视为首次提出。新增可检验因素是 dense 标签组织、全空间分层坐标和 source-mask 支持正则；需分别控制。 |
| N43；`report/n43/N43_MAIN_REPORT.md` | SOH 历史强探针和同域/跨域信息条件，不能由局部信号推断稳定 RAW 增量 | 强 SOH-only 升为主比较标准；本轮不声称 RAW 无条件信息。 |
| N45；`report/n45/N45_RETRIEVAL_REPORT.md` | 固定跨电池 key/value 检索的必要控制未通过 | 不构造 future-value bank，不把测试电池相似度检索包装成监督训练。 |
| N46；`report/n46/N46_FINDINGS_AND_DECISION.md` | 前缀辅助训练与三次前缀响应；PRFA/GLS 净效果未通过必要对照 | 单次 SOH 前向，直接真实 future supervision，无前缀辅助目标、gamma/ridge/GLS 或测试时优化；保留 N46 负结论。 |

## 当前可用证据与风险

用户随后提供完整 ZIP，三份 Markdown 与原交付逐字节一致。原包37项测试已在本机实测通过；本地29项集成测试加9项参考数值/更新路径测试合计38项通过。补齐参考后的工程修订 I01 将帽基、能量、掩码归约及乘法顺序对齐原包，不改变科学设定。四任务 source-only P0 重新审计结果以 `P0_SOURCE_AUDIT.json` 为准。缺包时的完整记录保存在 `p0_partial_6f8aef9c/`，不能将旧部分状态覆盖成当时已通过。

优势是保留强 SOH-only、同函数空间和掩码支持的可归因控制。风险包括非随机删失、源/目标映射变化、正则抑制真实拐点和多轮历史开发选择；新 split 不能消除这些开发暴露。本轮无新性能结论，也不以文献复核替代真实 S0 训练。
