# 静态早期参考：source整域留出预测资格结果

**STOP_STATIC_REFERENCE_TRANSFER**。完成256神经＋160Ridge＝416正式拟合，288执行单元；最终未完成/未启动/fit重试0；历史I/O中断1、同一fit工程续段1。
正式9967epoch、101452optimizer更新；调试/合成optimizer均0。

本轮只评分已封存的source内部留出预测，不运行inner/outer；数据来源域粗、四任务交叠且历史暴露不消除。C为提供运行容量代理，非统一RPT SOH或不可逆健康真值。

|组|全程MAE|RMSE|MAPE(%)|near MAE|
|---|---:|---:|---:|---:|
|H|0.136177310|0.184083470|49.931058493|0.007503796|
|H_STRONG|0.136645430|0.185348315|49.901351192|0.009274260|
|HM|0.287721271|0.375007409|67.620202666|0.060913240|
|HMR|0.262656226|0.333251228|63.142234498|0.067144725|
|RIDGE|0.153965327|0.205929155|50.212843789|0.003824875|

|固定比较|全程MAE相对收益|先平均seed风险的电池改善比例|
|---|---:|---:|
|HMR_vs_HM|0.08711572001774537|0.47594964271789436|
|HM_vs_H|-1.1128429631489558|0.39052630033508334|
|HMR_vs_H|-0.9287811271298079|0.2955387767496165|
|HMR_vs_H_STRONG|-0.9221735121662421|0.33289628865159837|
|HMR_vs_RIDGE|-0.7059440038969541|0.3214408474969696|

主比较有利任务3/4、有利独特域5/10；这些是点估计方向，不是独立泛化证明。

未通过门槛：at_least_6_of_10_distinct_domains_positive_vs_HM、seed_mean_battery_improvement_fraction_at_least_055_vs_HM、HMR_full_MAE_strictly_beats_H、HMR_full_MAE_strictly_beats_H_STRONG、HMR_full_MAE_strictly_beats_RIDGE、near_MAE_at_most_5pct_harm_vs_HM、near_MAE_at_most_5pct_harm_vs_H_STRONG、near_MAE_at_most_5pct_harm_vs_RIDGE

域、任务、种子、窗口、tau和支持完整保留在RESULTS/SUMMARY。主比较HMR对HM检验条件预测资格；强H/Ridge及near约束检验整体方案是否值得推进。后一类失败不等于R没有增量，前者通过也不能覆盖整体风险。

H/HM/HMR的400图/初值完全相同，但禁用输入槽造成有效活跃权重和优化条件不同。H_STRONG保留约93k实际计算的强H，Ridge在每fold非held selection内选原5值网格；这些控制仍不构成纯信息量或物理因果证明。

独立保存数组math.fsum复算1105650项PASS，最大绝对差4.547e-13；288个模型记录均与同fold同一held目标/mask按ID配对。

复算无新模型forward、权重反序列化、拟合、optimizer或原标签生成；标签来自已登记source_target的白名单解码。恢复回执沿用训练时同一推理实现，不冒称另一物理标签管线。

优势是实际折内统计、强直接函数参考、统一预测屏障和逐电池/近端风险检查。风险是C标签语义、既往暴露、粗域和2/5块小域、重复任务及活跃参数/优化差异；未分开协议代理与个体退化状态。执行和复算置信度高；机制、独立outer泛化与CCF B/A创新尚未证明。

本轮完成后停止，不增加seed、loss、骨干、D修复、联合微调或outer。若失败，保留当前静态表示的迁移边界，不反推全部RAW无信息；若通过，仅把问题列入针对性结构设计候选，不宣布新颖性。

工程执行说明：最终未完成拟合数为0，历史Windows I/O中断1次，另登记同一fit精确续段1次；重放optimizer更新0、新增模型拟合0。原断点epoch29/319与续段状态装载证据、私有原字节快照均保留。前29轮梯度累计未保存，续段覆盖仅为全程下界；未实测未中断反事实轨迹逐位一致。见INTERRUPTION_AUDIT、ENGINEERING_RECOVERY_LOCK及工程续段回执。
