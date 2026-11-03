# SD-Flow：最终研究判定

**本轮按注册矩阵完成；结论以完整双种子、所有域和反例为依据。**

P1共40个比较单元，复用C0四个seed42单元；实际新增训练88次，成功更新292300次。
P1 source-only扩展决定：TRIGGERED；选定骨干：M。P2/P3未触发不视为训练失败。

|组别|方法|队列|域等权MAPE%|native MAE|电池等权MAPE%|
|---|---|---|---:|---:|---:|
|P1|C0|source|1.987335|0.017586|1.970248|
|P1|C0|target|9.485714|0.088377|10.748218|
|P1|C-MU|source|1.993263|0.017733|1.978411|
|P1|C-MU|target|9.418177|0.087643|10.670564|
|P1|C-MS|source|1.882328|0.016784|1.916695|
|P1|C-MS|target|9.363160|0.086863|10.680226|
|P1|C-AU|source|2.013689|0.017880|2.045127|
|P1|C-AU|target|10.181168|0.094051|10.986866|
|P1|C-AS|source|2.093474|0.018546|2.108494|
|P1|C-AS|target|10.122238|0.093842|10.886216|
|P3_CONFIRMATION|C0|source|1.998435|0.017690|1.982455|
|P3_CONFIRMATION|C0|target|9.744225|0.090672|10.951842|
|P3_CONFIRMATION|C-MS|source|1.869520|0.016673|1.891103|
|P3_CONFIRMATION|C-MS|target|9.689918|0.090088|10.917937|
|P3_CONFIRMATION|C-MU|source|1.942997|0.017306|1.943078|
|P3_CONFIRMATION|C-MU|target|9.773476|0.091022|10.843714|
|P3_CONFIRMATION|CPTransformer-VIQ-FAIR|source|2.221366|0.019714|2.254160|
|P3_CONFIRMATION|CPTransformer-VIQ-FAIR|target|12.606833|0.115375|9.630890|
|P3_CONFIRMATION|BatteryMFormer-VIQ-FAIR|source|1.937488|0.017188|2.034529|
|P3_CONFIRMATION|BatteryMFormer-VIQ-FAIR|target|10.265203|0.095201|8.935622|

**共享作用、骨干交互与竞争力**

Delta_M和Delta_A分别来自同骨干S/U，保留全部域、两个种子和97.5%配对区间。交互为探索性95%区间，正交互单独不证明Mamba更强。
C0与新模型的比较改变整个候选结构，不能作为单层因果消融。成熟CP/BMF仅在P3触发后补种子，未触发时不构造同合同多种子胜出主张。

- Delta_M：MAPE减小0.055017个百分点，区间[-0.022398,0.125752]；MAE减小0.000781，区间[0.000079,0.001417]。
  各域MAPE减小：HUST=0.552103 (38/44电池改善)；RWTH=-0.226676 (15/48电池改善)；ISU_ILCC=-0.149132 (59/142电池改善)；MATR=0.043775 (60/103电池改善)。
- Delta_A：MAPE减小0.058930个百分点，区间[-0.010061,0.136892]；MAE减小0.000210，区间[-0.000454,0.000959]。
  各域MAPE减小：HUST=-0.866650 (8/44电池改善)；RWTH=0.781872 (48/48电池改善)；ISU_ILCC=0.038727 (103/142电池改善)；MATR=0.281770 (88/103电池改善)。
- M_vs_A_shared：MAPE减小0.759079个百分点，区间[0.604536,0.906225]；MAE减小0.006979，区间[0.005493,0.008383]。
  各域MAPE减小：HUST=1.577441 (33/44电池改善)；RWTH=2.709973 (48/48电池改善)；ISU_ILCC=-0.030875 (72/142电池改善)；MATR=-1.220224 (1/103电池改善)。
- M_shared_vs_C0：MAPE减小0.122554个百分点，区间[0.035189,0.216351]；MAE减小0.001514，区间[0.000691,0.002388]。
  各域MAPE减小：HUST=0.889232 (36/44电池改善)；RWTH=-0.523346 (1/48电池改善)；ISU_ILCC=-0.099958 (43/142电池改善)；MATR=0.224289 (75/103电池改善)。
- A_shared_vs_C0：MAPE减小-0.636525个百分点，区间[-0.838400,-0.423016]；MAE减小-0.005464，区间[-0.007412,-0.003389]。
  各域MAPE减小：HUST=-0.688209 (15/44电池改善)；RWTH=-3.233319 (0/48电池改善)；ISU_ILCC=-0.069084 (45/142电池改善)；MATR=1.444513 (103/103电池改善)。

**角色、状态阶数和额外监督**

GLOBAL/FIXEDGAIN是重新训练的角色消融，减少活跃参数；不能称等容量或物理因果。未来/历史Phi置identity与theta置换仅为冻结依赖诊断，可能产生分布偏移。
状态Jacobian固定theta、c及独立anchor，只表示预测敏感度秩。lambda、mu、gate和潜在坐标未被辨识成LLI/LAM等物理状态。
r8/r64为敏感性，核心r16未更改。多起点额外访问早期合法anchor监督；S/U同预算对照，不能把额外监督直接归功于共享。
各项是否实际触发、风险和成本分别见CAPACITY_SENSITIVITY、MULTICUTOFF_CONTROLS、STATE_ROLE_DIAGNOSTICS及逐单元文件。未触发项不能写成已验证。

**证据边界与主要决定**

输入仅前100条provided records的VIQ和point_mask，anchor由模型估计；没有实测SOH100、来源、温度、材料、额定容量或未来长度输入。继承上游相位mask的静态容量阈值限制，未重做全库清洗或认证整条上游无元数据。
四个target均历史曝光；双种子不是新的独立电池。source191次出现仅56个提供ID；本轮source区间不报告。target区间条件于这四域与已固定队列，不能外推任意未来来源。
共享限制函数类和参数数，收益可能来自正则化；理论条件收缩不构成SOH误差或跨域泛化保证。局部Mamba保留在Attention组，不能称全网无Mamba。
优势：同结构共享/非共享、两个条件骨干、固定标签与监督、保留所有域。风险：对角自治假设、前缀辨识不足、非唯一潜在坐标、历史曝光、有限来源、旧C0与新服务器环境差异。
主要后续决定：依据上表和配对证据评估候选；source过门只触发已注册确认，不等于target共享机制成立。第三种子、强对照、近远端及域反例必须同时限制创新主张。
本轮完成后停止；未恢复EPO/Carry/QSR、未改变r16、标签、划分或预算，未启动下一轮训练。完整计算与数值事实的置信度由独立复算支持；物理状态识别和未见域普遍优势没有得到此协议保证。

Delta_M：预登记效果条件未满足；配对区间均有利=False；同时超过C0的MAPE/MAE=True。不利域：RWTH,ISU_ILCC。
条件逐项：{'relative_MAPE': False, 'native_MAE': True, 'both_seeds': False, 'positive_domains': False, 'no_domain_degradation_over5pct': False, 'joint_window_safety': True}。
Delta_A：预登记效果条件未满足；配对区间均有利=False；同时超过C0的MAPE/MAE=False。不利域：HUST。
条件逐项：{'relative_MAPE': False, 'native_MAE': False, 'both_seeds': False, 'positive_domains': True, 'no_domain_degradation_over5pct': False, 'joint_window_safety': True}。
角色消融：[{'arm': 'A-GLOBAL', 'MAPE_gain': 0.5778942646199603, 'MAE_gain': 0.00515370380791938, 'per_domain': [{'fold': 'HUST', 'MAPE_gain': 0.595784298746806, 'MAE_gain': 0.005857196374419629}, {'fold': 'RWTH', 'MAPE_gain': 1.9510048768728079, 'MAE_gain': 0.016513154504642642}, {'fold': 'ISU_ILCC', 'MAPE_gain': -0.4572466180470798, 'MAE_gain': -0.004082576765216783}, {'fold': 'MATR', 'MAPE_gain': 0.2220345009072986, 'MAE_gain': 0.0023270411178320516}], 'positive_domains': 3, 'evidence': 'single_seed_retrained_role_test;parameter_counts_differ;not_physical_causation'}, {'arm': 'A-FIXEDGAIN', 'MAPE_gain': -0.5182555462514724, 'MAE_gain': -0.004437926346967144, 'per_domain': [{'fold': 'HUST', 'MAPE_gain': 0.02557579676485311, 'MAE_gain': 0.000376563705980576}, {'fold': 'RWTH', 'MAPE_gain': -2.189793600054007, 'MAE_gain': -0.01896074590874558}, {'fold': 'ISU_ILCC', 'MAPE_gain': -0.015086054729341214, 'MAE_gain': -0.00014447630967993896}, {'fold': 'MATR', 'MAPE_gain': 0.10628167301260483, 'MAE_gain': 0.0009769531245763796}], 'positive_domains': 2, 'evidence': 'single_seed_retrained_role_test;parameter_counts_differ;not_physical_causation'}]。仅单种子角色证据，不升级为物理因果。