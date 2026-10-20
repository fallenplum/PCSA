# 能源文献的问题证据与迁移边界

检索/核查日期：2026-10-20。下列三篇已读取公开全文及所列官方代码；未运行论文代码、未下载电池数据。它们提供问题依据，不证明本项目的新机制有效或新颖。每篇概括控制在约 200 英文词等量以内。

## 1. 同容量不等于同内部退化状态

**Li 等，Nature Communications 16:2776（2025）**，*The importance of degradation mode analysis in parameterising lifetime prediction models of lithium-ion battery degradation*。

- [原论文](https://www.nature.com/articles/s41467-025-57968-3)；[官方代码与数据入口](https://zenodo.org/records/14995785)。
- 读取范围：全文 Results、Methods、Discussion；代码包的 `readme.md`、`Run_long_Full_Exp1235.py`。未逐行审完全部模拟函数。
- 证据：SEI、SEI 加 dry-out、五机理模型可给出相近的容量/电阻拟合，但对 LLI、正负极 LAM 的拟合不同。额外退化模式观测才约束机理；五机理模型在部分温度/SOC 验证条件仍失败。
- 可迁移：用独立观测检验表征，而非用容量误差为潜态命名。不能据此假定本项目 RAW 已含足够信息恢复 LLI/LAM，更不能把存储区间叫作真实 SOC。
- 代码包 `Scripts_to_reproduce_paper.zip` SHA256：`b97ec00f7e063ecfa8eb3b3f727a764381fb89fc95415a586cf4a87b04db20cc`；官方 MD5 与实测一致。

## 2. 平均工况相同不保证相同未来退化

**Geslin 等，Nature Energy 10:172–180（2025；2024-12-09 在线）**，*Dynamic cycling enhances battery lifetime*。

- [原论文](https://www.nature.com/articles/s41560-024-01675-8)；[官方分析代码](https://github.com/geslina/dynamic_cycling_Nature_Energy_2024)。
- 读取范围：全文含实验方法；`figure3.ipynb` 的实际输入、拟合和 SHAP 代码单元。
- 证据：同类电池在控制平均电流及电压窗时，动态负载仍改变寿命；时间老化、休息和电流波形均有关系。这是特定化学体系和实验条件下的证据。
- 官方模型是以协议电流方差、峰频、高 SOC 休息等为输入的 XGBoost，不是前 100 条容量预测的同信息基线。绝对 RAW 既可能包含真实激励，也可能提供域线索；强制域不变可能删除有效信息。没有真实时间/工况证据时，不宣称已分离日历与循环老化。
- 已读 `figure3.ipynb` SHA256：`ac72727ce28805ef1936e3f2a98e73284418cc5959e1b1a45e9a5d7df77e5f2c`。

## 3. 信息约束可比网络复杂度更关键

**Che 等，Joule 9:102010（2025）**，*Diagnostic-free onboard battery health assessment*。

- [作者公开全文](https://web.mit.edu/braatzgroup/Che_Joule_2025.pdf)；[官方入口](https://data.matr.io/10/)；[官方代码包](https://data.matr.io/10/diagnostic_free_code.zip)。
- 读取范围：全文；实际代码 `func_health_diagnosis_prognosis.py` 的数据准备、编码/解码、损失和未来预测段，未运行。
- 细节：部分 V/Q/当前 EFC 输入编码为四状态，依赖外部半电池 OCP、完整低率曲线监督和重构约束获得机理含义；预测器接收四个预测状态、预测容量和当前 EFC。代码固定用额定容量和 EFC 尺度，不用单电池未来寿命归一化输入。
- 边界：低率 OCV 监督和半电池先验不是免费信息；未来标签曲线的参数化也不同于本项目固定记录偏移。该方法不是可直接插入的跨化学物理层。94 块额外测试电池是原集合子集，不能视为新增独立电池。
- 代码包 SHA256：`f9f681324ed460d2bee206fb41b22826dd48d80ed4601e7321c0c02f678f48fe`。

## 4. 补充边界线索，未完成全文阅读

Kim 等，Energy & Environmental Science 18:3784–3794（2025），*Degradation path prediction of lithium-ion batteries under dynamic operating sequences*，[DOI/原论文](https://doi.org/10.1039/D4EE04787G)。官方索引片段明确包含当前状态与**未来操作条件**。公开全文访问返回 403、所检索补充链接返回 404，未核到完整架构和代码，不称精读、不据其数字比较本项目，也不把它作为候选模块依据。

## 唯一建议的问题定义

**在容量历史、可观测工况和预测坐标明确、不给未来工况或测试域身份的合同下，前缀 RAW 能否提供可迁移的未来退化增量，而不只是修正共享预测器的全未来平均偏差？**

至少区分容量历史函数外推、共享预测器残差外推、给定容量历史后的 RAW 增量。将全未来平均偏差与去均值残余分开评分；二者的 MSE 分解不转写成 MAPE 的可加归因，也不据后验分量为部署模型提供未来信息。未知未来工况下，应明确是原实验协议延续，还是按训练分布平均的预测假设。

旧 N36 的自参考差分、近期冻结读出的残差修正、文献中有独立物理观测约束的潜态，是三种不同证据对象。最新读出的主要收益对应平均偏差项，不能因此讲成普遍的退化形状预测进步。本文不将旧 L 的上游限制推广到另行认证的 C-v1 provided-product 合同；产品级前缀证据也不自动认证原始仪器/容量物理语义。

**优势：**问题对应公认的状态非唯一性和工况变化，能够围绕主要假设设计信息匹配与必要消融，避免靠扩大模块包装创新。

**风险：**同 SOH 多机理不证明当前 RAW 足以辨识；操作协议既是线索也是真实激励；去均值形状改善可能不存在；未知未来工况限制确定性轨迹的解释；旧开发暴露不能被新划分消除。

**置信度：**上述文献问题依据及已读代码身份为高；当前数据存在可迁移 RAW 增量为低、待检验；把网络潜态解释成独立电化学机制为低。本文不承诺 CCF B/A 录用或高分，不把强基线建设本身写成新颖方法。
