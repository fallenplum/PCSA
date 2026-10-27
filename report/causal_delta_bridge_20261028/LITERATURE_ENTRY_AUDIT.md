# P2 文献进入核查：方法重叠、信息边界与实际阅读范围

日期：2026-10-28（Asia/Shanghai）。这是有界文献核查，不是 P2 实现、复现成绩或新颖性证明。没有读取本轮预测或 inner 标签，没有运行作者代码、安装依赖、训练新模型或修改冻结训练代码。

## 实际取得及阅读程度

|材料|实际访问和阅读|代码状态|
|---|---|---|
|DITING，ICML 2026|官方 PMLR 页面及21页 PDF 已取得；精读正文任务/方法、附录 C 算法、D.2/D.4 预处理和设置；未逐段核验全部证明及实验。不是仅凭摘要判断。|官方模型文件完整静态读过，另核 loader 与预处理文档；核心模块是明确的伪代码，不能完整运行。|
|Francom 等，Elastic Bayesian Model Calibration，JUQ 2025|33页作者 PDF 已取得；精读第3节（印刷页201-209），核对公式和可辨识性讨论；未完整复核两项材料实验。|作者 EFBMC 的 Python toy notebook 代码单元及 README 已静态阅读；没有执行 notebook 或确认依赖能运行。|
|BatteryMFormer，arXiv:2605.27044v1 / KDD 2026|官方 v1 HTML 可取得；实际读摘要、任务与输入定义、第3节相关接口、附录 C.1；未通读全部实验。|官方模型 forward 与数据 loader 局部静态核验，未完整复现训练。|

PDF 公式另做了可视核对：DITING 第5页、Francom PDF第8/10页。DITING 原始链接返回 application/octet-stream，网页 PDF 解析失败；只读下载后使用现有 PyMuPDF 读取和渲染成功。不能将这次工具解析失败写成论文不存在。

论文按上述出版/版本材料核查；代码是本次查询时官方仓库 HEAD 的固定快照，未证明其逐字对应论文投稿版本。静态可取得不等于已完成运行复现。

## 1. DITING：早期模板与差分不是空白领域

论文预测单个寿命标量，而非 SOH 全轨迹。其 Eq.(3)-(5) 将早期曲线嵌入，依据谱分布的 Sinkhorn 距离构造加权 medoid 模板 H，再取 R=X-H；Eq.(6)-(14) 使用三支耦合、反相驱动和奇对称非线性，将响应差异用于寿命预测。附录 D.2 还包含循环清洗、逐循环电压最大值归一化，以及寿命标签外推；这些规则不能直接替代本轮合法前缀合同。[官方论文页面](https://proceedings.mlr.press/v306/miao26d.html)，[正式 PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/miao26d/miao26d.pdf)。

本次核到的官方代码版本为 `b67f48373c591ca62c030fca257ee94910c974ce`。`HealthPrototypeConstruction.forward` 与 `TriCoupledDegradationManifestation.forward` 均抛出 `NotImplementedError`；文件明确说明完整实现尚未公开。因此状态是“公式和算法可读，核心可执行复现未就绪”，不是“官方完整代码已复现”。[固定版本模型文件](https://github.com/PHM-Batt/DITING/blob/b67f48373c591ca62c030fca257ee94910c974ce/DITING/models/DITING.py)。

对本计划的推论：P1 的固定前五槽 RAW 差分，与该文的嵌入空间模板残差不是同一实现，但“早期健康模板 + 相对残差 + 信号增强”已有直接近邻。论文上述构造没有给出 P2 式逐曲线单调 gamma 与显式位移分支；这项区别只能排除“逐字相同”，不足以证明候选新颖。其噪声抵消论证依赖对称及噪声条件，本轮尚未证明电池观测满足这些条件。

## 2. EFBMC：配准后幅值与位移共同保留已有明确先例

该工作在模拟器校准中联合处理对齐响应和 warping 的几何表征。Eq.(3.1)-(3.5) 使用 SRVF 和端点固定、保向的 gamma；Eq.(3.10)-(3.11) 分别建模幅值与相位响应并联合校准。第3.3-3.4节讨论正则、配准不确定性和可辨识性。因此“配准后仍保留位移信息”不能作为首次提出的通用思想。[期刊原文](https://epubs.siam.org/doi/10.1137/24M1644092)，[作者 PDF](https://research.tetonedge.net/Papers/Francom-2025-Calibration-JUQ.pdf)。

官方 EFBMC 版本 `9f39938a5ce224a828cafb8d7ac6f5fb1c4dd448` 的 toy 示例调用 `multiple_align_functions`，分别建立对齐曲线与 gamma 表征的 emulator，再共同加入校准实验。它依赖外部校准及 FDA 包，没有被本次执行。[固定版本 notebook](https://github.com/sandialabs/EFBMC/blob/9f39938a5ce224a828cafb8d7ac6f5fb1c4dd448/Python/EFBMC_Example_toy.ipynb)，[依赖说明](https://github.com/sandialabs/EFBMC/blob/9f39938a5ce224a828cafb8d7ac6f5fb1c4dd448/README.md)。

迁移限制：原校准任务的实验响应本来已知；电池前缀预测不能照搬成用目标未来 SOH 或未来曲线对齐。P2 若只拼接对齐残差和 gamma-u，首先应按 FDA 表示迁移基线定位。是否存在额外机制贡献，还需要自己的观测问题、固定规则和匹配对照。正则化选定一个分解也不等于唯一识别真实退化机理。

## 3. BatteryMFormer：必须先匹配信息预算

官方 v1 的第2.1节明确使用材料、封装、厂家、形成/充放电协议和温度等 aging-condition 信息；第3节包含条件化 decoder、退化模式 memory 和 temporal/SOC 双视图。其任务也是未来 SOH 轨迹，但原输入预算不同于本轮仅 VIQ/SOH。原论文的 SOC 术语不能替本轮存储索引区间赋予物理 SOC 含义。[官方 v1 原文](https://arxiv.org/html/2605.27044v1)。

官方代码版本 `febe174032ad4861fa057b9af23f5bcee8a8fb77` 的 forward 显式消费 `aging_condition_embedding`、`soc_input`、SOH 和 cycle-level features。未来轨迹编码位于训练分支，不能仅凭训练时使用标签便认定推理泄漏；实际迁移仍须分别审查训练/推理入口。[固定版本模型接口](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py)。去掉不可用元数据的适配版必须重新命名和匹配训练，不能把其结果叫完整原论文复现，也不能直接搬用原论文分数排名。

## 与本轮及候选图的差异表

|比较项|P1 固定 D|DITING|EFBMC|任务书 P2 候选|
|---|---|---|---|---|
|参考|本电池 canonical 1-5 槽 masked winsorized RAW 均值|早期嵌入的谱 OT/medoid 模板|实验或共同模拟响应模板|沿用固定 r；若新增 reference 入口，四组均须拥有|
|主要表示|逐点 X-r，加共同缺测信息|嵌入残差及耦合响应能量|对齐响应及 warping 几何表征|原始 D、对齐幅值残差 A、位移 P|
|预测目标|processed SOH 未来轨迹|寿命标量|模拟器参数/功能响应校准|仍是相同未来轨迹|
|与 P2 的最近重叠|已有原始自身差分|模板/残差/增强已有近邻|幅值和相位共同建模已有先例|不能用更换任务或增加分支本身证明新颖|

这里的差异是定义对照，不代表候选更好。P2 新增公共 r 信息时，旧 D 到新 G 的差值混合了信息入口和容量变化，机制归因应在同参考信息的 G/GA/GP/GAP 内完成。

## 对进入条件的限定结论

本文件只核查文献近邻及迁移边界，不读取 P1 结果，不能判定 D 是否通过数值门槛。它也没有生成配准位移、观察到新的曲线比较困难，或冻结任何 P2 实现。

优势：保留原始 D 能避免单纯对齐直接丢失位移线索；共同参考和同图对照有利于区分信息增加与表示效应。风险：位移可能是健康线索，也可能由采样/坐标或噪声造成；FDA 分解与正则不能自动区分两者。只有 normalized phase-time 或存储索引时，gamma 是观测坐标的重新参数化，不是已验证的相同电化学状态对齐。

因而，文献条件目前只达到“近邻重叠与输入边界已具体化”，没有达到“候选新颖性已证实”。后续还必须同时具备：P1 稳定增量、可复现的前缀几何困难、实质不同的主机制命题，以及冻结的实现与消融。没有这些证据，不进入 P2；也不把当前有界核查扩大为完整 SOTA/专利查新。

本次仅保存三份论文材料及各官方代码的必要静态入口，下载 SHA 与固定代码版本的回执保留本地私有 literature 目录。未执行 P2/P3 或任何额外训练。
