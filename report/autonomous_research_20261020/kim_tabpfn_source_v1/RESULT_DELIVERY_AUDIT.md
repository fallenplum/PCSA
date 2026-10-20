# 固定TabPFN外部基线：只读交付核查

2026-10-21。**所核正式预算、参数身份、保存制品及公开回执一致；未发现需要修改冻结结果的交付阻断。** 12个正式context全部完成，现有每单元恢复均满足事前`1e-5 Ah`绝对容差。这里核查保存证据，不重新运行模型，也不把工程通过解释成研究问题、在线信息边界或新机制已经得到证明。

## 范围与实际计数

本审只读取执行锁、完成回执、runtime/历史账本等metadata，并核对已登记制品的不透明SHA；对scaler JSON只比较两个已登记版本的字典语义是否相同，不公开任何均值或scale值。未反序列化joblib或权重，未解码context/预测/评分NPZ、原始TARGETS或传感记录，未新增fit、forward、优化更新、标签分析、网络刷新或Git操作。

|事项|实际保存证据|解释|
|---|---:|---|
|人工资格V2|4个context、17次predict、136个主模型forward|独立于正式source实验；最大检查差`5.69969413888316e-8 Ah`|
|正式source context|12次attempt、12次completed|HF/HP/HC/HO×3折，每单元恰好1次；登记失败、重试和未启动均0|
|正式predict|24次attempt、24次completed|12次原预测＋12次已有持久化恢复预测，不是24个不同模型|
|正式主模型forward|192次attempt、192次completed|每次predict内部8个成员；不将predict调用数当forward数|
|used-count guard|192次attempt、192次相等|每单元16次，结束均无遗留hook；只核这一路径和已执行输入|
|优化更新/新scaler拟合|0 / 0|上下文有拟合侧标签及预处理学习，不因零梯度而称零标签学习|
|单元自身held-out目标解码|0|不表示全局标签未暴露，其他fold可合法使用同一电池的拟合侧标签|
|数组独立复算|51901项、0失败|最大数值差`3.552713678800501e-15`，0新增fit/forward|
|最终outer/sealed评估|0|原额外8个高动态样本未由本阶段评估|

正式单元目录集合恰为`T001`—`T012`，每个有唯一claim和完整DONE；没有单元FAILURE。控制器登记12单元全部逐次发布，状态为`ALL_PREDICTIONS_PUBLISHED_NOT_SCORED`且其`scoring_calls=0`，无HALT。该控制器状态描述屏障发布时点，之后独立统一评分的完成由SCORING_DONE负责，并非状态矛盾。初版人工资格仅prepare、未执行的材料仍保留，不计作另一组人工fit或正式失败。

## 参数、精度与保存完整性

12个单元的参数SHA只有一个取值：

`570181ae74b950aa075c1b8126b2dfd917b2fd4b7e11b475479299f051a86f3c`

这是参数张量内容身份，不能与整个官方checkpoint文件SHA混为一谈。官方文件身份仍为预登记的`2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736`。每单元保存的runtime均记录1次参数加载观测、1次实际冻结，且推理参数未改变。192份forward精度观测均为参数/浮点输入FP32、autocast关闭、grad关闭；无网络或学习guard触发。实际checkpoint配置一致为`features_per_group=2`、`normalize_on_train_only=true`、`normalize_by_used_features=true`。

逐一核对了84份单元制品与36份context制品的已登记SHA，全部匹配：

- 每单元有完整`MODEL.joblib`、原预测、恢复预测、held-out行映射metadata、runtime、RUNTIME_LEDGER及claim；12份joblib合计504380616字节，仅做不透明哈希。
- 每单元有`CONTEXT.npz`、`SCALER.json`及角色metadata；CONTEXT身份与DONE绑定一致。12个保存scaler的JSON字典均与同fold旧拟合侧scaler相同，旧来源及对应旧回执SHA也匹配。重序列化后的换行/字节可不同，不声称新旧文件SHA相同。
- 12个RUNTIME_LEDGER的计数与DONE一致，模型/预测/replay各自哈希与公开回执一致。此处的历史是上下文及推理执行账本，**没有另行声称存在神经优化epoch/loss历史**。
- 执行锁中的18个代码/协议/测试身份均匹配当前本地字节。

本审没有重算joblib中的参数；“参数未更新”和实际dtype来自被哈希绑定的现有执行观测，不能包装成新一次独立模型执行。

## 现有持久化恢复的实际含义

12次已有恢复全部低于`1e-5 Ah`的绝对阈值（`rtol=0`）。其中10次回执差为0；`T004`最大差为`1.6689300519345807e-7 Ah`，`T007`为`1.478195190696141e-6 Ah`。因此正确表述为**12次恢复均通过容差，10次记录零差**，不能写12次全部逐值相同。主评分使用已冻结的原预测，恢复预测各自保存并绑定身份。

这些恢复调用已经包含在正式24次predict及192个forward内。本次只检查其保存回执与文件SHA，新增模型恢复和forward均0；不能把它命名为审计后又进行的独立checkpoint重放。人工资格的`5.70e-8 Ah`与正式恢复的`1.48e-6 Ah`也是两个阶段的不同统计量。

used-count相等及人工query压力测试支持已执行输入上的有限隔离检查，不证明所有潜在神经encoder路径或全部输入均不依赖同伴query。

## 标签、评分与研究边界

准备锁明确登记：按3个fold读取各自48个拟合侧目标，共144次目标文件解码（包含跨fold重复）；因此`preparation_is_globally_label_blind=false`。正式runtime使用已准备context，只包含自身拟合侧残差监督、query输入及观测anchor，不打开原SOURCE TARGETS。不能将runtime的0次TARGETS打开扩大成整个研究从未使用标签。

统一评分标签实际来自两个已评分保存包，记录为`saved_scored_labels_reused_not_independently_redecoded`。独立NumPy复算也以新保存评分包为误差源，重算21份raw网格形成的26份风险记录、全部模型/12单元摘要、主配对与全部固定secondary；包含6窗口、fold/首类及组级bootstrap。它没有重新解码原始目标、重组旧标签来源或核对私有逐电池指标表。本审只做该评分包/metadata和私有指标文件的不透明SHA核对，没有再次分析标签。

当前公开状态为`SCORED_EXPOSED_SOURCE_OOF_EXTERNAL_BASELINE`，解释状态为`DESCRIPTIVE_EXTERNAL_BASELINE_NO_ADVANCEMENT_GATE`。原144次与99次实验、它们的STOP不回写。额外合成预训练、8成员集成及context学习改变预算；固定模型的效果不能直接归为我们的新网络机制，也不与旧模型算力/学习预算匹配。容量Ah不是认证SOH，提供记录坐标不认证物理时序或在线发布；已给定计划不等于未知未来预测；已暴露source OOF不称独立测试，query/ensemble成员不当独立电池。

## 隐私与发布状态

公开结果、评分完成/复算回执、执行锁、屏障/证明及12份公开单元回执的私人Windows绝对路径、UNC与常见凭证格式扫描均0命中。公开结构未发现原始电池身份、逐电池目标/预测、完整context、scaler数值或权重。单元编号和参数/制品SHA属于匿名执行身份，不等于其私有内容。带拟合标签/预处理状态的joblib和context文件应继续只留本地隔离目录。

已有保存发布收据记录：12份单元预测屏障提交为`bebdcca768a5792e642fc74ced249f1d8663417c`，发布证明/评分时核验的远端HEAD为`1a880598d526bc769c6ab490c1e4c7931e7c03fc`；各对应公开JSON与控制器记录SHA一致。本审没有新增网络或Git核验。

**审计时本轮最终结果、复算及评议文件尚待根代理统一提交、推送并核远端。** 不能把这一步写成已经完成。以上既有预测屏障发布，与后续最终交付发布是不同阶段。SHA均为本地执行原字节身份，Git换行规范化及尚未跨平台复跑的限制继续保留。

**优势：**预算、资格/正式分账、逐单元保存和参数身份有可核证据。**风险：**本审范围限于保存metadata与字节完整性，不是数据合同重新认证、独立模型实现、泛化确认或普遍query独立证明。对所核交付一致性的置信度高；不使用“全部一切安全”之类超出范围的结论。

## 核心公开字节身份

|文件|SHA256|
|---|---|
|`TABPFN_RESULTS.json`|`1c2bcb5d06e1a895f280bd163014955372643eaf740f9649611c04dbdebb92cf`|
|`SCORING_DONE.json`|`d970a83d01ac632cbed4011958f6597d330cc9b944f81686467e7008cbe821f4`|
|`INDEPENDENT_RECOMPUTATION.json`|`1882ab224058901d97c35b0078101083786ca3e19ea9fd58175f579aefee9ab9`|
|`EXECUTION_LOCK.json`|`aa0e107d8972a3fd43bf3b4fb067d92eb3557e2a581807c554f92866c8406058`|
|`PREDICTION_FREEZE.json`|`df8d04dc7ee8fa7aa3a3bbeea66076e586e206f9cbf852a83a394876b9c38bb1`|
|`PUBLICATION_ATTESTATION.json`|`cecae5d1d8dd974c4735027a50892c5615b839eafcd81617dd5f1a868e352269`|

结论为保存制品与预算核查通过，最终发布待根代理完成；没有因此增加任何模型调用或改变研究停止规则。
