# 原监督支持与既有失败边界：P0零新增拟合审计

**关键结论：MATR的72/128零source-train query并未承载原test主表的任何评分点。不能把这个节点数直接作为原MATR失败的解释。**四任务原test的每个有效dense评分点，其最近canonical query均有source-train监督，且该dense坐标在source-train中存在观测标签；全部原评分点都在最大受训query以内。

本审计只复用V1已封存、已开发暴露的数据和预测，不读取新候选test表现来设计模型，不重做标签或分组、不删除电池。原all人口为ISU G1/G2共57次测试电池出现、MATR MG1/MG2共20次。B_joint为原near与far均有观测支持的同电池固定交集，分别40次与12次；不是根据模型误差筛出的子集。

## 逐角色观测支持

|任务|role|电池|原mask最早|原mask最晚|n_train=0 queries|最大受训query|原future点|near点|mid点|far点|最近query无监督点|超过最大受训query点|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|G1|train|99|101|4904|3|4884|95565|8866|25319|61380|1|22|
|G1|val|14|101|3269|3|4884|17261|1268|3600|12393|0|0|
|G1|test|29|101|3483|3|4884|22248|2661|7088|12499|0|0|
|G2|train|102|101|4904|3|4884|107334|9183|26022|72129|1|22|
|G2|val|12|101|1227|3|4884|6505|1071|3284|2150|0|0|
|G2|test|28|101|2656|3|4884|21235|2541|6701|11993|0|0|
|MG1|train|39|101|2235|72|2223|24033|3899|11022|9112|0|12|
|MG1|val|6|101|915|72|2223|4101|600|1800|1701|0|0|
|MG1|test|10|101|878|72|2223|4900|1000|2826|1074|0|0|
|MG2|train|39|101|2235|72|2223|23799|3899|10913|8987|0|12|
|MG2|val|6|101|868|72|2223|3792|600|1780|1412|0|0|
|MG2|test|10|101|1015|72|2223|5443|1000|2955|1488|0|0|

逐query的n_train、n_val、n_test_observed见 `../../results/mamba_flow_v2/P0_QUERY_SUPPORT.csv`（4×128=512行）。完整dense观测、窗口、全队列分母和比例见 `P0_ROLE_DENSE_SUPPORT.csv`。min/max来自原V1.1 mask，不以真实寿命或未来有效长度归一化查询。

必须区分三件事：source-train的dense标签观测支持、128个query上真正进入训练loss的监督、以及最近query支持标签。dense点按固定最近canonical节点归类，中点平局归较早query；这个分类不是声称每个dense点都直接进入训练loss。另单独报告超出最大受训query的范围，未用test支持构造新特征。

G1/G2各3个零监督query，最大受训query=4884；MG1/MG2各72个，最大受训query=2223。MATR原test最大观测坐标为878与1015，所以72个无监督尾部query不等于MATR原评分点发生了监督范围外外推。它们仍限制对2223以后轨迹的主张，但那里没有本轮原test标签可验证。少样本、支持数稀疏、来源差异、函数类或优化失配仍未被分别排除。

## 原主表、支持分层与同电池人口

|来源|冻结模型|人口|Full native MAE|有支持电池出现|评分点|
|---|---|---|---|---|---|
|ISU_ILCC|Ridge_S_A|all|0.03481081253050594|57|43483|
|ISU_ILCC|Ridge_S_A|B_joint|0.03571951500385741|40|39212|
|ISU_ILCC|Ridge_RAW_A|all|0.021356059099578058|57|43483|
|ISU_ILCC|Ridge_RAW_A|B_joint|0.022879629234307947|40|39212|
|ISU_ILCC|HierMamba_Direct_A|all|0.02284204996693997|57|43483|
|ISU_ILCC|HierMamba_Direct_A|B_joint|0.023479294121077646|40|39212|
|ISU_ILCC|HierMamba_Flow_A|all|0.01959056322860304|57|43483|
|ISU_ILCC|HierMamba_Flow_A|B_joint|0.021165230092451547|40|39212|
|ISU_ILCC|HierGRU_Flow_A|all|0.019073671421851773|57|43483|
|ISU_ILCC|HierGRU_Flow_A|B_joint|0.02022991544324193|40|39212|
|ISU_ILCC|HierMamba_Flow_B|all|0.018527706957860296|57|43483|
|ISU_ILCC|HierMamba_Flow_B|B_joint|0.020083316890240226|40|39212|
|MATR|Ridge_S_A|all|0.010528948328651136|20|10343|
|MATR|Ridge_S_A|B_joint|0.017415860434821562|12|7362|
|MATR|Ridge_RAW_A|all|0.013231003770109202|20|10343|
|MATR|Ridge_RAW_A|B_joint|0.020159166329068827|12|7362|
|MATR|HierMamba_Direct_A|all|0.024974803890654932|20|10343|
|MATR|HierMamba_Direct_A|B_joint|0.02153023169196807|12|7362|
|MATR|HierMamba_Flow_A|all|0.02565123370801213|20|10343|
|MATR|HierMamba_Flow_A|B_joint|0.021860927796706328|12|7362|

原all与B_joint的full/near/mid/far MAE、RMSE、bias全部重放，与旧逐G/seed表最大绝对差为0。`P0_SUPPORT_STRATA_RISKS.csv`保存5280行：原dense主表、canonical-query诊断、最近query n_train=0/>0与最大受训query内/外，均按同一原人口登记。无支持层记NO_OBSERVED_SUPPORT，保留registered与unsupported计数，不伪造误差或删掉这批电池。

风险顺序为点→电池→协议组→来源，再对G和配对seed等权平均风险；确定性Ridge不重复充当独立seed。分层没有改变旧主表，也没有把不含评分点的尾部删除后冒充提升。

## 可以排除与仍未知的解释

已排除的是“原MATR主评分失败仅由评分点落在n_train=0尾部导致”这一直接解释。没有排除训练样本少、每query有效支持数小、协议分布差异、容量/优化与共享预测函数参数化等因素，也没有建立其中任何一个是唯一原因。ISU原Flow改善、GRU Flow更强、MATR双强Ridge均胜出的负结果全部保留。

优势：标签、人口和主评分保持一致，支持分母可追溯。风险：数据和test已多次开发暴露，支持重叠不是泛化证明，最近query分类只是描述。执行和主表重放置信度高；具体失效机制归因仍低。P0不决定新增超参，按任务书继续P1/P2。

支持图见 `../../results/mamba_flow_v2/P0_SUPPORT_COVERAGE.svg`：红色阴影标source-train无标签query区域，竖线标最大受训query；绿色旧test线仅用于描述。图没有删掉无监督query或无评分区域。
