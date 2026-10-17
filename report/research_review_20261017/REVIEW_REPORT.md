# PCSA A–D 证据与研究方案评审

**本轮完成数据/标签追溯、历史证据复算、三篇原文与固定代码审查，以及1个条件候选的结构评审。结论是先补足因果前缀和标签来源，当前可进入训练的候选为0。** 新训练、新电池模型推理、新split和最终outer评价均为0；N46/SMHT停止决定保持。

审阅基线为SMHT归档 `6e78844d3cf22fcde40e55189c13c29fe533e533`，新分支 `codex/soh-evidence-literature-review`。当前根目录属于另一仓库且有用户未提交内容，本轮没有覆盖它，也没有把根目录内容混入PCSA提交。公开文献/代码仅缓存在本地忽略目录，不提交第三方全文、数据或权重。

## A：可观测信息与标签

交付：[16项来源矩阵](A_INFORMATION_LABEL_MATRIX.csv)、[数据与标签审计](A_DATA_LABEL_AUDIT.md)、[43份源码与身份证据](A_SOURCE_EVIDENCE.json)。

最重要的区别是：**模型forward只接前缀，不等于前缀本身仅由过去生成。** 现存SOH处理代码先对全序列做修复/插值，另可能筛除末SOH较高电池或补最多50圈尾部，再由loader截取前100个位置。历史记录绑定处理目录和摘要manifest，但没有把每个缓存点绑定到当时原始/processed PKL、生成脚本版本及点类型。

保持前100个合成原始输入完全一致，仅改变index105，当前Tongji处理函数会改变index99；该零训练反例证明函数存在可达未来依赖。**它没有证明旧缓存的实际发生率**，本轮也没有打开真实数组来估计。四份既有折文件的不解码SHA均匹配登记身份；结论为 `CAUSALITY_NOT_ESTABLISHED`，不是宣布所有历史结果作废。

RAW为 `[B,100,4,300]`，charge/discharge各150个slot，第四通道是合成坐标。已有6个source样本的重建审计支持capacity分支，但不能推广为全库同一生成路径；不能将相同index叫同电压/实测SOC。SOH阈值EOL、processed长度、mask终点和官方Life标签必须分开；mask=1并不能证明该点未经修复、插值或外推。

历史分数可保留为既有离线协议下的预测证据；部署合法性、真实退化信息与RAW条件增量的解释需要补足上游合同。下一轮若修复输入/标签，必须新版本登记，不能将旧selected分数拼入新主表，也不把新split称为消除历史开发暴露。

## B：失效机制及正反证

交付：[16条假设账本](B_HYPOTHESIS_EVIDENCE.csv)、[失效机制报告](B_FAILURE_MECHANISM_AUDIT.md)、[216个输入SHA及1329项数值核验](B_EVIDENCE_INPUTS.json)。这些检查是既有风险CSV的只读复算，不是1329个独立实验。

| 问题 | 有支持的证据 | 反例或限制 | 当前结论 |
|---|---|---|---|
| SOH-only强下限 | N43/N46/SMHT均有强Ridge/MLP；N46同轮SOH MLP优于P_FULL | N1的SOH归因实际SKIPPED，不能假称已完成 | 所有新候选必须保留强SOH与直接函数基线；这不证明RAW零信息 |
| SOH给定后的RAW增量 | N43 SNL同域K10/25有曲线关联；N36 delta-only有方向性差异 | N36编码参数化不完全匹配；同条件个体对应未建立，跨域负迁移真实存在 | 只保留有限条件问题，不主张普适RAW前兆 |
| 个体相对/检索信息 | N45主混合较M4均值+0.172983pp | 只2/4域胜错配value/源均值；覆盖未达门槛；SAED自身参考特异性不稳 | 不能只凭总体混合收益归因正确参考。N45是SOH-key，不直接否定learned RAW pair |
| 观测误差→未来修正 | N46辅助训练B1有有限方向性信号 | P_FULL较B1仅+0.001952pp，未过0.03pp；P_ISO四域更好 | 保留aux信号，停止PRFA/GLS当前独立有效性主张 |
| 输出层次/支持约束 | H0较Dense均值+0.018746pp | 仅2/4域、1/2seed正，区间跨0；H_FULL停止 | 不将H0改名晋级，不把压低细节能量当准确率收益 |
| Mamba递推必要性 | M8有完整source内部OOF匹配比较 | 简单局部CNN复现大部分表现，连续carry相对Reset不稳定 | 不预设SSM专属收益，局部网络是必要强对照 |

上述行分别对应不同source-validation、inner域留出或source OOF估计目标，**不跨表排名**。本轮归档没有重新打开最终outer结果；M8表的outer=0/1/2实际是source OOF折。历史开发暴露、共享电池与有限seed仍保留在解释中。

## C：原文公式、官方实现、信息边界

交付：[三篇模块差异矩阵](C_TRANSFER_DIFFERENCE_MATRIX.csv)、[BatLiNet/IC²ML精读](C_BATLINET_IC2ML_AUDIT.md)、[ShifTS精读](C_SHIFTS_AUDIT.md)。三份正式PDF、26份固定代码文件的身份均保存；论文正文与可访问代码的具体差异单列。

| 工作 | 原文与代码实际支持 | 不能直接迁移的解释 |
|---|---|---|
| [BatLiNet](https://doi.org/10.1038/s42256-024-00972-x) | 原标量寿命模型使用RAW差值学习；跨电池推理加回source参考的已知寿命 | 标量参考寿命不能生成逐时距SOH；改成轨迹差需要新的参考value/mask合同。作者GitHub已固定，出版社CodeOcean v2返回403，未声称二者字节等价 |
| [ShifTS](https://arxiv.org/html/2510.14814v2) | 历史与源真实未来X构造代理监督；推理从历史预测代理并聚合目标 | 不是测试时获得未来X，不是输入依赖Mamba门，不保证电池代理可预测或长期增量，也不同于N46短prefix误差外推 |
| [IC²ML](https://doi.org/10.1016/j.jpowsour.2025.239148) | 同一容量增量矩阵形成cycle与局部二维表示；默认10→50滑窗；3项MSE监督 | 非前100圈一次预测4900位置，非新增传感模态；没有RUL=SOH阈值穿越的一致性损失 |

还核实了所审IC²ML版本RUL cross-attention仅1个key/value token，权重恒1且无query残差，因而该选择性模块退化；结论不涵盖其trajectory self-attention或论文全部实验。ShifTS代码有均匀logits的严格阈值训练边界。本轮只做独立数学/接口合成检查，不是对这些论文的性能复现。

## D：唯一候选及训练资格

交付：[逐层结构、基线、消融与失败应对](D_CANDIDATE_REVIEW.md)、[机器可读决定](D_REVIEW_DECISION.json)。

C1仅针对已有局部证据支持的SNL source内部K25条件问题：分charge/discharge槽的简单RAW局部编码，与SOH直接预测主干结合；source-train同条件/同SOH电池对的真实未来差仅作训练辅助，推理不调用donor未来。共41,000参数，强SOH-only容量匹配组40,938；这是层公式核算，尚未实现训练或产出预测。

成对目标等价于预测残差的图Laplacian重加权，不新增观测或独立标签。需要无pair、同pair SOH/SOH+C、正确/错配RAW、等degree随机图及普通CNN对照；C仍变化时必须有condition-only/SOH+C，不能用RAW识别组别解释个体增量。图间mask可能不同，只固定交集规则/归约并报告实际支持，不能用未来mask选图。

**当前训练资格为0**：因果前缀、实测标签来源、原始cycle映射和同条件RAW对应增量尚未全部证明。先补A合同，再判断问题是否仍存在；失败则保留强SOH-only及负结果，不自动增加第二个网络、adapter、SSM或Horizon Correction。该草图也尚未建立论文创新性，不用“已有模块组合”冒充新机制。

## 验收与复现

[复核命令及缓存依赖](REPRODUCE.md)；[最终交付审计](DELIVERY_AUDIT.json)。对照复核已修正配对图掩码和条件控制两处歧义，记录于PEER_REVIEW.json。

优势是把输入合法性、统计增量与模型机制分开，保留原始反证和具体迁移假设。风险是上游来源闭环未完成、条件支持有限、历史开发暴露；本轮审计不能提供新的泛化收益。对固定文件/实现与复算结论置信度高，对C1会改善预测的置信度低，未给无数据依据的成功百分比。
