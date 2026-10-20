# 旧 PCSA：生成、辅助监督与残差外推的实际边界

2026-10-21，只读问题重评。优先复用 `report/research_review_20261017/B_FAILURE_MECHANISM_AUDIT.md` 等已存在审查，另核 **恰好6个核心源码**；工作树 HEAD 为 `5fb9ef427ce1c7badd20d58b5f1e152333955bfb`。六文件均与下列精确 Git 对象逐字节相同。本轮新增训练、模型调用、数据/预测数组、checkpoint、原始标签和 outer 访问均0；只使用 Git log/show/rev-parse 读取版本，未切分支或修改 Git。以下历史数字是已有报告/聚合决定的引用，不是本轮重算或新实验。

**结论：不能将“生成未来轨迹”“先学辅助目标”“从早期误差适配未来”泛称为尚未探索的创新。旧实现已覆盖未来 SOH 的因子重构、潜状态/退化率 rollout、辅助因子监督、前缀辅助训练以及预测器残差外推；但在此次六文件与复用审查范围内，没有确认“自回归生成未来充电 V/I/T 或 V/I/Q → 独立 SOH 估计器”的完整两阶段系统。** 后一句是有限覆盖结论，不是全仓库排查证明，更不是文献无先例或立项通过。

## 1. 实际输入、目标和部署路径

| 旧方法 | 实际图与监督对象 | 部署时需要什么；不是什么 | 已有强控制及决定 |
|---|---|---|---|
| **N5 / N5R / N5P** | N5先审未来 SOH 标签几何；N5R做 masked fixed-grid 和寿命归一化 PCA/原型的 **oracle 重构**；N5P以冻结历史表示探测寿命、形状、首未来水平的可预测性 | N5R的真实寿命和验证系数是诊断特权，不是部署输入。N5P部分对照仍是 partial-oracle；仅其全预测 probe 不依赖真实未来因子。未生成 cycle 内 RAW | N5原128点完整有效要求失败：`N5_INVALID_PROTOCOL`。N5R/P诊断门通过，不等于训练预测器已外部泛化；N5P frozen H0 已受 source-validation 选模暴露 |
| **N6 因子解码** | 前100记录的 RAW+SOH/physical 进入共同历史主干；预测8维形状系数、`log1p(remaining_life)`、**首未来 SOH 水平**。训练未来 SOH 的 source-only PCA 解码后，以**预测寿命**将归一化形状映射到固定query；与 direct 输出零初始化 `tanh` 标量融合。除轨迹损失，另监督三个因子 | 推理只用观测历史、学得的 source PCA/统计量和预测因子；不传真实目标寿命/形状。预测水平并非已观测首未来真值，也不能称当前 SOH 的硬锚点。这里“曲线”是 **SOH–记录轨迹**，不是未来充电 V/I/T | 同数据顺序、seed、预算、选模的 direct 控制；四开发fold仅2胜2负，`N6_MIXED_OR_INCONCLUSIVE`。R/S辅助对照见下文；没有已验证的新型 RAW 生成器 |
| **SAED0 自参考** | prefix绝对分支与 `X − reference` 的局部卷积+历史Transformer；self reference为最早5记录均值，global reference由 source-train 供给，零标量门融合；输出 direct SOH queries | 推理仍需要当前电池已观测 RAW/physical、mask；global为源参考先验。相对编码只作用于**已观察历史**，不是预测未来 RAW。该 model 文件返回queries，外部anchor处理沿用既有SAED0执行审查，本轮没有越过6文件重读其runner | self较A0 +0.047162 pp，但较同参数global −0.008985 pp，仅2/4胜；M1 gate失败。其原方案M2/M3未启动，只能限定于该SAED0路线 |
| **后续 SAED3 动力学** | prefix曲线局部token→两条学得历史流→latent；从观察SOH anchor出发，依已知query嵌入逐步更新latent，输出非负rate并累积积分为SOH。名字thermodynamic/kinetic不认证机理 | `forward(curves,physical,mask,anchor)` 无未来 RAW、未来控制计划或真实寿命参数。**确有未来潜状态 rollout，但输出的是SOH率/轨迹，不是未来充电曲线重建** | SAED3实际 `COMPLETE`、screen gate FAIL。后续2×2归因D1相对D0单seed四fold均坏；H1编码曾有正向，但等active参数多seed后净差不稳。不能将SAED0“operator未启动”误套整个SAED历史 |
| **N43 信息探针** | K=10/25/50/100 的 SOH、固定45维 V/I/Q 区间摘要、早8记录均值/OT/欧氏参考变化、已观测prefix工况；Ridge/MLP直接预测 future SOH residual并加本电池anchor | P4/P7已含SOH，不能叫RAW-only；P7只是**过去工况摘要**，不是已知未来计划。rFFT沿存储采样索引，不认证物理时间/SOC。无future RAW监督或rollout | 同信息简单SOH-only是强下限；四K的OT门槛均不通过。K100 SOH Ridge/MLP为2.855154%/2.951383%，P4为7.682593%/3.231753%。SNL同域早期曲线增量必须保留，不推出普遍RAW无信息 |
| **N45 检索未来残差** | key是SOH100、相对前5均值的降幅、线性趋势及Pearson；bank value为source真实future SOH−source anchor，带mask；Top5、temperature .1，目标anchor+加权value，再以 .25 固定混合M4 | 目标仅需SOH prefix及排除身份用的prefix fingerprint；RAW不参加key相似度。source future属于训练/存储先验，不是目标电池未来观测。**bank检索不是未来RAW生成，更不是未训练的可学习Adapter** | 固定A2较同权重M4 +0.172983 pp、3/4域正，却仅2/4胜错配value、2/4胜source均值，覆盖门亦失败；`STOP`，Gate B Adapter未训。共同支持控制仍未修复特异性失败 |
| **N46 prefix response / PRFA** | 对K100、K50、K75各编码一次；后两者预测在全K100内已观察的SOH位置，响应 `y_support−mean.detach()`；学得低秩basis以GLS/ridge解系数，再对K100之后的SOH查询加修正。base另有前缀辅助SOH损失；head未来监督不反传共享base | 需要prefix RAW/physical、观察SOH和mask；CE/EE槽固定零。支持标签只来自记录≤100；源future仅作训练/评分监督，不进forward。**这是共享预测误差向未来的函数外推，不是生成未来RAW后估SOH** | B0、同辅助B1、普通pool/response MLP、IID/isotropic/错配response等控制齐备。`STOP_PRIMARY`：P_FULL对B0 +0.183912 pp，对B1仅+0.001952 pp；P_ISO四域均更好。不能继续主张PRFA/GLS独立有效 |

源码关键位置：N6 `build_fold_targets`115、`N6FactorizedModel`198、训练辅助损失357–362；SAED0 `relative_curves`111、`forward`128；SAED3 `forward`205；N43 `inputs`102、`target_arrays`123、`ridge_queries`143；N45 `Bank`44、`query`62、`blend`87；N46 `prefix_summary`267、`forward`286、`training_losses`360。行号以本次固定版本为准。

输入名也不能混用：SAED0既有语义审查中的canonical四通道是 `[V,I,Q,normalized_coordinate]`，第四项不是实测SOC；N43明确只选前三个V/I/Q，温度另属P7的已观察工况摘要。不能把旧RAW的Q通道当作新论文V/I/T里的T。N46支持索引为 `k+h−1`：K50/75对应的实际标签只在记录51–75/76–100内，均已被K100前缀观察；这与部署时读取未来真实测量或以生成未来RAW为中介不同。

## 2. 哪些阳性信号可以保留，哪些解释已受限制

- **因子辅助监督不等于生成式预训练。** N6 R1（因子辅助、fusion固定零）较R0由1.827311%降到1.790972%；但另一匹配restart路径S1较S0由1.685114%升到1.730160%。这是不同初始化路径下的单seed开发证据，不能只引第一条证明所有辅助目标有效；三个辅助对象是未来SOH因子，不是未来 V/I/T 自回归训练。[N6辅助报告](../N6_ABLATION_REPORT.md)
- **前缀辅助损失与解析残差适配必须分开。** N46的base损失是 `future_MSE + .1*prefix_support_MSE`，head单独优化未来修正。B1相对B0已经改善0.181960 pp，几乎解释P_FULL相对B0的差值；且Tongji的辅助路径反而受损。支持拟合MSE下降不保证未来主风险改善。该有限信号不重命名为新主候选，也不支持RAW生成必要性。[N46归档决定](../n46/N46_FINDINGS_AND_DECISION.md)
- **不能只选SAED的负结果或正结果。** SAED3R单seed编码H1D0曾较H0D0 +0.055398 pp、4/4正；三seed等active参数H0PM对照后仅+0.007068 pp、1/3seed正。SAED4普通全局/局部融合F2较capacity F0 +0.050519 pp、3/3seed正；baseline-preserving 4R的local B2较B0却−0.006895 pp，horizon gate较local仅+0.002570 pp、1/3seed正。这些为source-validation选模风险，不能跨路径均值归因。[既有全族审查](../research_review_20261017/B_FAILURE_MECHANISM_AUDIT.md)
- N43的SNL同域曲线摘要、N45部分混合改善是有条件阳性反例；均未稳定证明跨域个体对应，也没有检验完整生成系统。强SOH-only/直接函数、同辅助和同容量/参数化控制不是可省略的弱基线。[N43主报告](../n43/N43_MAIN_REPORT.md)、[N45报告](../n45/N45_RETRIEVAL_REPORT.md)

## 3. 对“未来曲线生成→SOH”新论文评审的约束

已经覆盖的研究空间包括：用未来标签学低维可重构SOH先验、由历史预测因子再解码、潜状态按horizon递推后积分SOH、辅助目标改变共享表征、源未来残差检索、从前缀预测误差解析适配未来。**只把这些环节改叫generation、world model或decoder，不构成实质差别。**

此次未确认的具体对象是：先从合法早期观测生成尚未观察的 **cycle内充电测量序列**，再以独立健康估计器消费生成结果。这与N6“生成SOH本身”、SAED3“积分SOH率”、N45“借用源未来SOH”、N46“预测器残差外推”对象不同；但该差别只划清旧代码边界，**不证明额外中介表示能超越同信息直接预测，也不证明它新颖**。生成误差、诊断解码误差、未来操作假设及两阶段监督成本都须由论文实际方法/官方实现核定；本文件不借摘要补完尚未核到的步骤。

优势是旧研究已有可复用的强反证：同辅助、同参数化、源均值、错配、强SOH-only，以及支持拟合对未来收益脱节的记录。风险是旧方法共享既有加工数据和历史开发暴露，读取forward不认证上游标签严格可部署；本轮没有重新审数据/因子统计或恢复checkpoint，不能写“旧风险因共同输入自动抵消”。N5几何通过、SAED潜变量名称、N43局部关联均不足识别真实电化学因果。

后续只能据新论文已核公式/代码比较信息和目标对象；本评议不产生新候选、训练矩阵或恢复旧预算。N5无效协议、N6混合结论、SAED各自阶段边界、N45 STOP与N46 STOP_PRIMARY均保留。

## 4. 六文件的精确代码身份与未重读范围

| 文件 | 与工作树逐字节一致的最后修改commit | SHA256 |
|---|---|---|
| `scripts/run_n6_factorized_decoder.py` | `90c9d1fe72b234d1ec9aa965c3c4ba49ccaa5eb5` | `b94850d358d4bc33f31ba5f7e780464964c0a6a2c52cc2ddc15b745094ae2da2` |
| `src/models/saed0/model.py` | `69b542daecb01ac0db42a3499fcd0cdc37544647` | `1de47f18c9c525814faa71eee94ca04ea40efcdf942d48e422a258f23b18bea5` |
| `src/models/saed3_electrochemical_dynamics/model.py` | `665c8ef18e91efd9a26709a86b49dfc5f70fe01d` | `8d5eb1110dec6790178471f20aae8b2a2bad52e1a217a9fe8c52eeeec4e0a64d` |
| `scripts/n43_common.py` | `a52865ac3ca92a65bf77f9b7b6f508f5e64b4473` | `2ffe23d8826dff7d4e4b9cb7a3598e4b4e7f73acef8e46aaa97b6c8f55ba7e38` |
| `scripts/n45_retrieval.py` | `c0c03a1f9ee4951080e4b5cceb727f361e783256` | `fd56dc4651effb77bef5ce3d356c4f142a54d3bfd68ad8a4f822ad23c6d40bc1` |
| `src/models/n46_prefix_response/model.py` | `f1b88af1e265cdd304048c89f69c4dbd3fdf77eb` | `63f1f18383f4fd376afb7cb8ad36248784df6da3c4d30e90b9727494dcfe258e` |

N5/N5R/N5P的独立脚本、SAED1/2A/3R/4R的完整forward/runner、N43继承的训练循环和N45/N46全执行器**没有**作为第7个核心文件重读；相关结论复用上述既有实现审查、`N5*_DECISION.md`、`N6_DECISION.md`及SAED公开聚合DECISION/COMPLETION。SAED3原screen的COMPLETE/FAIL和后续归因数字已读取其聚合JSON核对，但未读取任何样本或权重。代码图和精确版本判断置信度高；未重读路径保留原审查边界，不能声称本轮全栈独立复现。
