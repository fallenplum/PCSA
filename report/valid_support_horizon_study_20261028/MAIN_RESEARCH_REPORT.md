# V1.1 支持下的匹配基线与跨度利用实验

所有 source 选择封存后统一读取 inner 开发结果。主指标为 native MAE；先电池内平均，再域等权，再 seed 风险等权。Ridge 无 seed。

## 完整轨迹与同电池队列

|队列|聚合|方法|MAE|RMSE|bias|电池|点数|
|---|---|---|---:|---:|---:|---:|---:|
|all|four_domains|N|0.02393342115|0.03130986852|0.0002702260792|415|286922|
|all|exclude_Tongji|N|0.02926416929|0.03856052968|-0.001152748609|346|268412|
|B_joint|four_domains|N|0.02549164828|0.03241606511|-0.005483719857|293|252443|
|B_joint|exclude_Tongji|N|0.03036280684|0.03922233932|-0.00380588365|292|251961|
|all|four_domains|A|0.02784467267|0.03463476007|-0.005787528098|415|286922|
|all|exclude_Tongji|A|0.03511716976|0.04362422526|-0.008072709468|346|268412|
|B_joint|four_domains|A|0.0286253394|0.03490642104|-0.009593322101|293|252443|
|B_joint|exclude_Tongji|A|0.03549118863|0.0435093193|-0.01115277222|292|251961|
|all|four_domains|D|0.02584494888|0.03118931831|-0.009317695865|415|286922|
|all|exclude_Tongji|D|0.03228562937|0.03890511592|-0.0135053682|346|268412|
|B_joint|four_domains|D|0.02733073509|0.03225442456|-0.01426224872|293|252443|
|B_joint|exclude_Tongji|D|0.03395728394|0.0401930291|-0.0172080577|292|251961|
|all|four_domains|Ridge-S|0.06447308646|0.08347892466|-0.02215662381|415|286922|
|all|exclude_Tongji|Ridge-S|0.07330510636|0.09551804737|-0.03191758507|346|268412|
|B_joint|four_domains|Ridge-S|0.05628014857|0.07247321014|-0.01654133227|293|252443|
|B_joint|exclude_Tongji|Ridge-S|0.06028573767|0.07866740594|-0.0215512536|292|251961|
|all|four_domains|Ridge-A|0.06360695753|0.07699663633|-0.02447814619|415|286922|
|all|exclude_Tongji|Ridge-A|0.07077167494|0.08546382021|-0.03255351058|346|268412|
|B_joint|four_domains|Ridge-A|0.06724075052|0.08164446096|-0.03682773435|293|252443|
|B_joint|exclude_Tongji|Ridge-A|0.0694972739|0.08300117181|-0.03446949165|292|251961|
|all|four_domains|Ridge-D|0.06516020956|0.08335335571|-0.01969191384|415|286922|
|all|exclude_Tongji|Ridge-D|0.06938304409|0.08850647036|-0.03692275954|346|268412|
|B_joint|four_domains|Ridge-D|0.06549150243|0.08647347367|-0.003355072863|293|252443|
|B_joint|exclude_Tongji|Ridge-D|0.05915410756|0.07578748605|-0.02975196964|292|251961|
|all|four_domains|C_N|0.02409512586|0.03122056728|-0.0004874782943|415|286922|
|all|exclude_Tongji|C_N|0.02957185264|0.03856992197|-0.001778810822|346|268412|
|B_joint|four_domains|C_N|0.02596283285|0.03266977904|-0.00624142423|293|252443|
|B_joint|exclude_Tongji|C_N|0.03065360149|0.03922349541|-0.004431945863|292|251961|
|all|four_domains|C_D|0.02579794052|0.03118989984|-0.009190533968|415|286922|
|all|exclude_Tongji|C_D|0.03228458426|0.03896955703|-0.01307553153|346|268412|
|B_joint|four_domains|C_D|0.02739831409|0.0323619283|-0.01413508683|293|252443|
|B_joint|exclude_Tongji|C_D|0.03386586101|0.04015890351|-0.01677822103|292|251961|
|all|four_domains|G|0.02496891101|0.03046532197|-0.007383352264|415|286922|
|all|exclude_Tongji|G|0.03112461711|0.03794114304|-0.01103406248|346|268412|
|B_joint|four_domains|G|0.0260252405|0.03111564729|-0.01228000909|293|252443|
|B_joint|exclude_Tongji|G|0.03236265565|0.03876495052|-0.0141407043|292|251961|
|all|four_domains|H|0.02531233287|0.03069624987|-0.008254008097|415|286922|
|all|exclude_Tongji|H|0.03158251292|0.0382490469|-0.01219493693|346|268412|
|B_joint|four_domains|H|0.02649496554|0.03147478487|-0.01336040147|293|252443|
|B_joint|exclude_Tongji|H|0.03298895571|0.03924380063|-0.01558122747|292|251961|

## 固定跨度

|队列|跨度|方法|MAE|电池|点数|
|---|---|---|---:|---:|---:|
|all|near|N|0.00800554155|415|39984|
|all|mid|N|0.02419218853|412|107798|
|all|far|N|0.039777326|293|139140|
|B_joint|near|N|0.008062530619|293|28271|
|B_joint|mid|N|0.02443856988|293|85032|
|B_joint|far|N|0.039777326|293|139140|
|all|near|A|0.008587890955|415|39984|
|all|mid|A|0.03135550207|412|107798|
|all|far|A|0.03578761326|293|139140|
|B_joint|near|A|0.009226498187|293|28271|
|B_joint|mid|A|0.03044871172|293|85032|
|B_joint|far|A|0.03578761326|293|139140|
|all|near|D|0.008478915398|415|39984|
|all|mid|D|0.0272125425|412|107798|
|all|far|D|0.03414416346|293|139140|
|B_joint|near|D|0.00869043557|293|28271|
|B_joint|mid|D|0.02739265924|293|85032|
|B_joint|far|D|0.03414416346|293|139140|
|all|near|Ridge-S|0.0161377099|415|39984|
|all|mid|Ridge-S|0.07629073077|412|107798|
|all|far|Ridge-S|0.06519201449|293|139140|
|B_joint|near|Ridge-S|0.01613506271|293|28271|
|B_joint|mid|Ridge-S|0.06234861992|293|85032|
|B_joint|far|Ridge-S|0.06519201449|293|139140|
|all|near|Ridge-A|0.02502084449|415|39984|
|all|mid|Ridge-A|0.06526360849|412|107798|
|all|far|Ridge-A|0.09974095506|293|139140|
|B_joint|near|Ridge-A|0.02330902418|293|28271|
|B_joint|mid|Ridge-A|0.06058849722|293|85032|
|B_joint|far|Ridge-A|0.09974095506|293|139140|
|all|near|Ridge-D|0.01665085074|415|39984|
|all|mid|Ridge-D|0.07427998301|412|107798|
|all|far|Ridge-D|0.05783420377|293|139140|
|B_joint|near|Ridge-D|0.0121699569|293|28271|
|B_joint|mid|Ridge-D|0.07592697206|293|85032|
|B_joint|far|Ridge-D|0.05783420377|293|139140|
|all|near|C_N|0.008463471351|415|39984|
|all|mid|C_N|0.02455378347|412|107798|
|all|far|C_N|0.03975223417|293|139140|
|B_joint|near|C_N|0.00868628276|293|28271|
|B_joint|mid|C_N|0.02516196959|293|85032|
|B_joint|far|C_N|0.03975223417|293|139140|
|all|near|C_D|0.008397224027|415|39984|
|all|mid|C_D|0.02715308077|412|107798|
|all|far|C_D|0.03411358645|293|139140|
|B_joint|near|C_D|0.008757204084|293|28271|
|B_joint|mid|C_D|0.02746853861|293|85032|
|B_joint|far|C_D|0.03411358645|293|139140|
|all|near|G|0.00830263742|415|39984|
|all|mid|G|0.02659110911|412|107798|
|all|far|G|0.03236785979|293|139140|
|B_joint|near|G|0.008485190364|293|28271|
|B_joint|mid|G|0.02656846943|293|85032|
|B_joint|far|G|0.03236785979|293|139140|
|all|near|H|0.008302974146|415|39984|
|all|mid|H|0.02681015345|412|107798|
|all|far|H|0.03269130441|293|139140|
|B_joint|near|H|0.008485707503|293|28271|
|B_joint|mid|H|0.02689175271|293|85032|
|B_joint|far|H|0.03269130441|293|139140|

## 预算与 source 选择

逐单元 epoch、best_epoch、预算受限标记见 TRAINING_LEDGER.csv；偏移、融合权重、Gram 与退化原因见 SOURCE_CONTROLS.json。

|context|arm|seed|epochs|best epoch|budget limited|
|---|---|---:|---:|---:|---|
|outer_HUST__inner_ISU_ILCC|A|42|56|46|False|
|outer_HUST__inner_ISU_ILCC|A|3407|44|34|False|
|outer_HUST__inner_ISU_ILCC|D|42|80|71|False|
|outer_HUST__inner_ISU_ILCC|D|3407|80|74|False|
|outer_HUST__inner_ISU_ILCC|N|42|45|35|False|
|outer_HUST__inner_ISU_ILCC|N|3407|58|48|False|
|outer_ISU_ILCC__inner_MATR|A|42|23|13|False|
|outer_ISU_ILCC__inner_MATR|A|3407|24|14|False|
|outer_ISU_ILCC__inner_MATR|D|42|46|36|False|
|outer_ISU_ILCC__inner_MATR|D|3407|40|30|False|
|outer_ISU_ILCC__inner_MATR|N|42|60|50|False|
|outer_ISU_ILCC__inner_MATR|N|3407|80|77|True|
|outer_MATR__inner_Tongji|A|42|39|29|False|
|outer_MATR__inner_Tongji|A|3407|59|49|False|
|outer_MATR__inner_Tongji|D|42|73|63|False|
|outer_MATR__inner_Tongji|D|3407|27|17|False|
|outer_MATR__inner_Tongji|N|42|53|43|False|
|outer_MATR__inner_Tongji|N|3407|78|68|False|
|outer_RWTH__inner_Stanford_2|A|42|51|41|False|
|outer_RWTH__inner_Stanford_2|A|3407|60|50|False|
|outer_RWTH__inner_Stanford_2|D|42|53|43|False|
|outer_RWTH__inner_Stanford_2|D|3407|80|72|False|
|outer_RWTH__inner_Stanford_2|N|42|25|15|False|
|outer_RWTH__inner_Stanford_2|N|3407|34|24|False|

## 对称校准效应

|比较量|值|
|---|---:|
|C_N_vs_N_relative_gain|-0.006756439365|
|C_D_vs_D_relative_gain|0.001818860362|
|C_D_vs_C_N_relative_gain|-0.07067050307|
|raw_D_minus_N_native_MAE|0.001911527728|
|calibrated_C_D_minus_C_N_native_MAE|0.001702814666|
|fraction_of_D_penalty_removed_by_symmetric_calibration|0.1091865207|

## 研究判断

主出口：**UNRESOLVED_BUDGET_LIMITED**。

Q1：通过对称 source-only 偏移校准比较 C_N−N、C_D−D、C_D−C_N；D 原始全程误差代价及校准后剩余代价的数值见 calibration_effects。普通校准已达到或优于 H 的完整误差。N/D 相关训练明显受预算限制，当前信息表达的充分性仍未决。

Q2：N/D 相关配置在 80 轮上限且最佳位于最后五轮，相应问题预算内未决；不自动追加训练。

## 解释边界

优势：本轮共享初始化配对、目标支持与选模预算；对称偏移校准和常数融合提供低复杂度控制。

风险：inner 是已暴露开发域；source-validation 同时用于 epoch 选择和低维校准。Bootstrap 是开发数据条件效应量，不校正模型选择，也不保证未知域效果。

容量支持按已有 V1.1 分类；保留提供的 cycle 坐标语义。结果不证明完整 80% EOL、物理因果、新颖性或 SOTA。新旧协议同时改变支持、MAE 选模和 epoch 上限，不能将变化仅归因于 mask。旧 P1 NO-GO 维持原记录。

B_joint 与完整队列分别解释；Tongji 的稀少支持另以预固定三域等权敏感性报告。所有跨度、域、seed、支持计数和固定比较完整保留。

置信度：对已完成计算和本轮受控比较为高；对未知域、机制和新颖性结论不作外推。
