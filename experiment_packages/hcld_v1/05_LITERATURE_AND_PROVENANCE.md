# 05 原文、代码与本轮阅读范围

本轮为文献核查和设计，不是“已完整复现所有原论文”。以下是2026-10-18实际访问的原文/正式页面或官方代码。没有使用未确认的BatteryGPT发布日期/结果作为设计依据，也不以搜索摘要代替所有方法推导。

## 1. 问题和邻近方法

**BatteryMFormer (KDD 2026)**
- 原文：https://arxiv.org/html/2605.27044v1
- DOI：https://doi.org/10.1145/3770855.3818948
- 本轮核对§2、§3.1–3.2、§6；已经有SOC-view局部跨圈MLP聚合、temporal-view、aging-condition-aware decoder以及memory。其limitation明确讨论规则实验到不规则/噪声现场的差距。
- 官方源码：Ruifeng-Tan/BatteryMFormer，`models/BatteryMFormer.py`，本次读取前210行，blob `7275a00b065c043eda5e94f905488f753fa81933`，默认master。`SOCPatchEncoder` Conv1d局部patch后按固定patch index对100记录做MLP聚合。不是没有局部建模的弱对手。
- HCLD与它的待验证差异：不假设固定index是物理同位置；任务学习region，SOH/时距条件读取，显式记录质量及学习策略。没有证明这些机制普适优于BMF。严格输入S/VIQ表不能混入aging metadata基线分数。

**Degradation mode analysis (Nature Communications 2025)**
- https://www.nature.com/articles/s41467-025-57968-3
- 支持“容量/电阻变化不唯一确定退化模式”的背景；不证明每种VIQ都可辨识退化模式。此轮检索核对身份，全文入口一次返回internal error；不称本轮重读了全部正文。先前对话已有正文讨论，设计不依赖未取得的定量结果。

## 2. 模态训练动机

**Improving Multimodal Learning Balance and Sufficiency through Data Remixing (ICML 2025)**
- 正式：https://proceedings.mlr.press/v267/ma25c.html
- 原文：https://arxiv.org/html/2506.11550v1
- 本轮核对warm-up多头、分类CE与batch重组、末尾关于辅助模态有限信息的局限。
- HCLD仅借鉴明确记录各分支学习/联合训练的设计思想；不复制分类信心选样、CE/KL或数据remixing算法。30epoch预热和回归aux=.1都是我们的初始工程参数，不是作者已经验证的电池最优配置。

**Balancing Multimodal Training Through Game-Theoretic Regularization (NeurIPS 2025 / MCR)**
- 正式：https://papers.nips.cc/paper_files/paper/2025/hash/f5784de266e45bd09333721b0a602b61-Abstract-Conference.html
- 原文：https://arxiv.org/html/2411.07335v3
- 本轮核对§2相关训练方法、ensemble必要对照、§4.4/§5及A11关于保留模态有效信息不等于学习协同的讨论。
- 不把输出对RAW敏感当成正确增量；不直接移植分类互信息/JSD到MSE并称严格MI估计。不强迫两路信息或梯度贡献相等。

## 3. 替换骨干

**Mamba-2 / SSD (ICML 2024)**
- https://proceedings.mlr.press/v235/dao24a.html
- 官方：state-spaces/mamba，`mamba_ssm/modules/mamba2.py`，本轮读取37–135行，blob `36b16d4715ed2d753697167d65da5e6abba22017`。
- 核对d_state/expand/headdim/ngroups、d_ssm%headdim约束以及dt_bias特殊参数。没有跑本机kernel或电池任务。小配置需要单独数值/计算检查；不能把官方语言建模速度比复制为电池加速比。

**xLSTM (2024；官方区分原NeurIPS系列与Large)**
- 原文：https://arxiv.org/abs/2405.04517
- 官方：NX-AI/xlstm，README，本轮读取前160行，blob `2e7952811a080a97887b889040cdb7b0b071604a`。
- 非语言任务推荐block stack；Large7B和原NeurIPS实现不是同一架构版本。此轮未精读所有sLSTM/mLSTM算子，也未下载权重。进入P2前Codex必须固定选定模块commit并检查forward/state/precision。

**Neural ODE**
- https://arxiv.org/abs/1806.07366
- 原始神经ODE方法来源；本设计的非负rate积分本身不自动构成latent Neural ODE。

**Physiome-ODE (ICLR 2025)**
- https://arxiv.org/abs/2502.07489
- 正式作者全文：https://www.ismll.uni-hildesheim.de/pub/pdfs/Kloetergens_Physiome_ODE.pdf
- 本轮核对摘要与发表信息，作为“ODE是否有效取决于数据/任务”的旁证；没有复现其50个数据集，也不把其结果外推到电池。

## 4. 当前PCSA证据身份

- 分支：codex/soh-evidence-literature-review。
- commit：4693f62003df1e5febeaa036e16e584580de3ae0。
- 本轮重新读取 `report/research_review_20261017/A_DATA_LABEL_AUDIT.md` 开头与来源；`B_FAILURE_MECHANISM_AUDIT.md`的SOH/RAW正反证。
- A文件blob：8648f72cc2dd17e83c3559c96a4ea76fcc27f1f0。
- B文件blob：2c3a4c71f97f5e2f8e4703c145a2e065b9197e53。

**注意：blob是文件内容身份，不是commit。** 官方仓库本轮部分使用默认branch取得文件，上述blob可核对具体内容；实际Codex运行前须固定完整commit、依赖版本和本地修改，不能把此处默认分支当永远不变。

## 5. 可允许的创新表述

现成算子和模块可以形成方法贡献；将已有模块用于尚未解决的观测与学习问题，并提供可复用的设计原则及充分证据，比声称首次使用attention更有意义。

先讲现有方法已做到什么，再说明本方案具体改变的假设、信息通路与优化机制。是否有创新性不以简单探针是否胜出作前置判断；效果、归因与适用边界通过公平实验给出。不能因为官方实现某行有边界情况就否定整篇论文，也不能拿提出者的表述代替本任务验证。
