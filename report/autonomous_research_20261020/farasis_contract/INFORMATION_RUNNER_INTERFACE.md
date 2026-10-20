# 低容量条件信息外壳：接口与验收范围

2026-10-21。当前交付是可审阅实现和合成验收，**本次外壳实现未调用真实前缀构建、information prepare或正式fit**；不等于数据资格通过或信息增量成立。完整科学合同见同目录`PROVIDED_CAPACITY_INFORMATION_PROTOCOL.md`，独立缓存产品资格见`PRODUCT_CONTRACT_QUALIFICATION_PROTOCOL.md`。

## 前置条件及顺序

1. 固定32例source前缀全部DONE和公开回执一致；独立产品资格角色完成并给出PASS证书。该资格角色会解码已保存TARGETS产品，不能宣称全局label-blind；information prepare只核证书和绑定哈希，不重新解码TARGETS。任一资格冲突保留并停止整个fit阶段。
2. `python scripts/run_farasis_capacity_information.py --prepare`：核32例身份与artifact哈希，按DONE计数及INPUT历史核支持。全部constructible且有合法可得历史的电池生成预测队列，不按未来点数删单点电池；≥24电池各有≥2个不同未来时间、≥12组、4fold及各内部拟合/验证侧有支持才锁定。准备阶段0fit，两个直接函数网格同时固定。
3. 每次`--run-next`只完成一个锁中单元，依次为fold0的H/IT/ITV、fold1的三组，直到fold3。每单元固定15次内部拟合及1次最终重拟合；总预算192次。内部组fold先从完整18注册原组的拟合侧固定，再映射可预测电池，不因缺组重排。已成功单元先核完整artifact/账本/锁哈希并跳过；失败或残留claim一律停止，不自动retry。
4. 各单元完成后由根控制器发布匿名回执。全部12完成后，再调用一次`--run-next`只核验并生成`PREDICTION_BARRIER.json`，新增fit为0；这一步不评分。
5. 根控制器核Git远端并发布barrier，另提供发布凭据后，才可`--score --publication-receipt <receipt.json>`。外壳不执行Git，也不自行认证远端。凭据须含`status: PUBLISHED`、40位小写`published_commit`、`prediction_barrier_sha256`和`public_lock_sha256`。仅有flag不能绕过12个完整成功回执及固定预测包。

## 信息与保存边界

每个训练单元只有其拟合侧unit白名单可调用TARGETS读取器。held-out预测只接INPUT、允许的RAW摘要和统一366点网格，不含其未来时间、mask、点数或标签。其他fold的同一source目标可以合法作拟合标签，不声称所有OOF目标从未读过。身份核验会按字节hash缓存工件，包含TARGETS及Arrow；这不是把其内容解码成模型输入。

每单元私有保存16个joblib估计器、16份预测网格、scaler数组、候选内部分数、训练账本和恢复重放账本。每个joblib恢复后对同批前缀生成网格，与保存前预测逐元素严格一致；评分只对冻结网格插值，不调用估计器或新增fit。完整私有单元工件清单及16次账本全部纳入成功复核。

各window的水平/残余MSE由该电池在该window内的误差单独去均值，不复用全程bias；不同window的分解不能直接相加。若最强对照主MAE恰为0，相对收益分母为0，资格decision为`INCONCLUSIVE_ZERO_CONTROL_RISK`，不能当普通STOP阴性，也不准据此启动下一阶段。

私有根为`.cache/autonomous_research_20261020/farasis_contract/provided_capacity_information`；公开根为`results/autonomous_research_20261020/farasis_capacity_information`。公开只保存匿名汇总、候选选择、计数和哈希，不含权重、逐电池标签/预测、原标识或私人绝对路径。

## 科学解释的预先限制

当前合同不将Cell Type作为部署特征；H只给静态nominal，尚未覆盖所有可部署的静态设计信息。电压摘要可能提供产品类型、批次或SOC窗口代理。因此ITV的增量只能表述为**相对于本次H/IT特征与有限学习器的预测增量**，不能推断给定所有可知设计信息后仍有健康信息，更不能把型别分类能力当成先进网络的研究依据。

这项限制**不阻断当前固定192次拟合**：原问题已经限定为有限特征和学习器的比较，未承诺识别条件健康机制。判断置信度为高，依据是两种科学目标所需条件信息不同，而不是预判实验结果。即使资格门槛通过，也应结合固定by_type/group及level/shape结果检查收益来源；若要将方向推进为条件健康创新，必要时另立合同，以真实可部署的静态设计信息作强控制再验证。本轮不补控制、不改特征或预算，不自动启动下一轮。

## 实际验收及局限

外壳14项合成检查通过：包含标签开前拒绝、H不读取RAW、prepare不解码TARGETS/不fit、缺原组不重排、STOP证书拒绝、合成预算历史保留、排他claim/HALT、16次模拟调用及joblib恢复、成功工件变动拒绝、缺12回执拒绝、评分无fit/无模型forward、零风险对照未决，以及分窗口独立去均值。完整单元以假估计器替代`core.fit`，每次验收套件有16个**mock调用，不是sklearn fit**。

外壳新增合成sklearn fit为0；既有核心验收已消耗2次，统一合成预算目前为2/16。旧核心验收的协议SHA保留为历史身份；新外壳验收另外绑定澄清后的当前协议，不能将旧测试改写成验证过新外壳。模型实际拟合与公式正确性由另行保存的核心人工验收支持，外壳mock测试本身不能证明真实数据管线已跑通或指标正确。正式数据资格、所有192次拟合与全局OOF评分尚待根控制器分别执行。
