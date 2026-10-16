# 投稿证据就绪决定（v2）

**内部证据包已完成本轮修订；超出已知锚定/归一化/FiLM技巧的新方法或物理状态机制贡献仍未建立。** N30的有边界正面结果保留，不能据此保证CCF B/A或录用。补充既有对照后，应进一步收窄创新主张，而不是启动更多fits。

本轮依据固定研究提交`cdc1ac55c24130ebe00010accba214e34f58ea0b`和main固定提交`0d7ced3792f555cec10cda69c512bce9ad008246`中的报告、源码和必要完成清单。所有实验数字直接照录，未读原始记录、逐电池指标或预测数组，未重算电池统计、p值/CI，未导入模型、加载权重、训练或测试评分。四份v1原件保留，见[修订记录](REVISION_LOG_ZH.md)。

## 可以声称

1. **N30已完成且在其锁定协议内有匹配收益。** 60/60 fits、十域三seed；ABS 3.529104%、ANCHOR 2.763750%，报告增益0.765353 pp，9/10域正向，域增益重采样95% CI [0.334245,1.220121] pp；同时披露SNL恶化0.627585 pp。训练和评价均采用锚定，不是仅测试后处理。不能再把它列成待做外层。
2. **TH1已有168/168格开发面板。** 7骨干×2坐标×4fold×3seed，既有决策TH1_MODERATE_GENERALITY。DLinear不是NLinear。当前TH1→T1 CoordinateDataset→N1A V4的cf=False置零CE/EE，与报告及注释的SOH/CE/EE说法不一致。当前路径两坐标同信息；抽查ABS/ANCHOR清单均带训练后来源补齐标志，不独立认证历史加载器。
3. **N24已停止其具体变换。** 12新W1+12复用H0，四fold及三seed均值均恶化。当前`mean(axis=(0,1))`混合循环与异单位V/I/Q，得到位置向量而非逐通道均值。它不是完整NLinear/RevIN，不能推导正确维度归一化普遍失败；当前源码不单独证明历史执行身份。
4. **独立CP与简单SOH-only对照已有完成证据。** CP-FM/PCSA为seed42的24/24 screening，paper_multiseed_complete=false，72是三seed计划；训练预算不同，不是匹配因果控制。N43四任务K100锚定Ridge 2.8552%、MLP 2.9514%、既有SADT 3.1814%，应保留简单模型竞争力，不能与N30跨协议排名。
5. **合成数组合同14/14通过。** 只验证N24轴差异与跨单位耦合、SOH-only居中不触碰V/I/Q或CE/EE，以及TH1 V4屏蔽；PASS不表示预测改善或历史身份认证。测试可独立复现，无原始数据、GPU或模型依赖。

固定来源、代码定位和逐项限制见[主张矩阵](CLAIM_EVIDENCE_MATRIX_ZH.md)。

## 不能声称

- add-last、一般实例归一化或条件仿射算子本身首次提出；增加NLinear/RevIN扫描或补fits也不会改变先例关系。
- Full−A0成立即状态调制机制成立。NoPattern单seed的NoState 3.598635优于ModOnly 4.130553和SummaryOnly 3.771392；该约束必须保留，但也不能扩展成所有状态信息普遍无效。
- 24/24即72/72、TH1即完整NLinear/RevIN、N24即正确维度归一化反证，或当前代码等于已认证历史执行。
- legacy、N30、N43与raw-only分数可组成同协议排行榜。main基线90/90和服务器108/108完成只各自成立。
- 旧窄CI代表任意未知域保证；main固定域内电池重采样和N30十个已观察域增益重采样不是同一统计量。
- 当前raw合同PASS等于完整实测链/历史canonical认证；mask endpoint等于EOL；数组位置等于物理循环；当前潜在跨cutoff代码解释证明历史泄漏。
- raw-only歧义或工况回转机制已成功。前者仍NO_SUPPORT_FOR_PROPOSED_AMBIGUITY，后者仍NO_GO_EVENT_COVERAGE；4来源35实体1400窗口无符合A→B，另6来源52实体阶段UNKNOWN，0事件不否证容量回转。

## 缺口与停止决定

SOH通道自身居中/加回的同协议控制可作为未执行缺口登记；**绝不把SOH标量从异单位V/I/Q统一相减**。不启动NLinear/RevIN扫描，不修改或重跑N24，不补TH1或CP训练，不新建corpus，不加载权重或扩展horizon。其它未建立主张先收窄，详见[最小控制清单](MINIMAL_MISSING_CONTROLS_ZH.md)及[创新边界](NOVELTY_BOUNDARY_ZH.md)。

下一项值得回答的科学问题是：在明确的数据产品与共同协议中，原始曲线相对可见SOH历史及简单锚定模型提供什么可重复、可转移的额外预测信息，其适用边界由什么可观测条件决定？当前尚无充分答案；本文件登记问题，不构成启动授权。

本包发布目标为研究分支的新`research/life_stage1_20261016/submission_evidence/`，仅包含文档、v1修订快照和合成合同源码/结果。发布后以独立本地回执记录最终commit及逐文件读回，不在待发布正文中预写成功。无原始记录、电池身份、私有绝对路径、输入快照或输入文件哈希清单。

RevIN原PDF此前受浏览器验证限制，核心定义已用作者官方项目/实现核对，仍不声称逐页核对完整PDF。作者行政信息、目标刊会与录用预测不在本证据包范围。scalar-wave NO_GO、N46 STOP_PRIMARY、raw-only停止和工况STOP_CANDIDATE_NO_EXPANSION均持续有效；没有待接管的训练。
