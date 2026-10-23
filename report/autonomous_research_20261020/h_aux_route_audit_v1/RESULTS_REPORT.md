# H主预测器与辅助残差：source内部功能路由结果

**STOP_H_AUX_ROUTE_DIRECTION**。192次新神经fit与64次旧H_STRONG复用均完成；新增真实基线拟合0。
正式7428epoch，配对更新75414次，两个优化器实际step合计150828次。
合成资格在锁前消耗8次实际optimizer.step；本轮评分不新增任何fit、forward、权重反序列化或optimizer调用。

四视图分别为共同tH的H-only/融合(C_BASE/C_FUSED)，以及各臂自身fused源验证选中checkpoint的H-only/融合(S_BASE/S_FUSED)。晋级只用S_FUSED，不混用epoch、读出、候选或种子。

|部署组|full MAE|full RMSE|MAPE(%)|near[100,150) MAE|
|---|---:|---:|---:|---:|
|H|0.136177310|0.184083470|49.931058493|0.007503796|
|H_STRONG|0.136645430|0.185348315|49.901351192|0.009274260|
|RIDGE|0.153965327|0.205929155|50.212843789|0.003824875|
|I_H__S_FUSED|0.138404967|0.187094270|49.788715172|0.008591762|
|I_MR__S_FUSED|0.183104217|0.244129539|53.487371674|0.015128635|
|J_MR__S_FUSED|0.172652186|0.232120441|52.066814650|0.015118968|

|候选|全部性能门|同时优于两对照的域/10|未通过条件|
|---|---|---:|---|
|I_MR|False|4|seed42_vs_H_STRONG_full_MAE_relative_gain_at_least_002, seed42_vs_H_STRONG_near_MAE_harm_at_most_002, seed42_vs_H_STRONG_full_RMSE_not_worse, seed42_vs_I_H__S_FUSED_full_MAE_relative_gain_at_least_002, seed42_vs_I_H__S_FUSED_near_MAE_harm_at_most_002, seed42_vs_I_H__S_FUSED_full_RMSE_not_worse, seed3407_vs_H_STRONG_full_MAE_relative_gain_at_least_002, seed3407_vs_H_STRONG_near_MAE_harm_at_most_002, seed3407_vs_H_STRONG_full_RMSE_not_worse, seed3407_vs_I_H__S_FUSED_full_MAE_relative_gain_at_least_002, seed3407_vs_I_H__S_FUSED_near_MAE_harm_at_most_002, seed3407_vs_I_H__S_FUSED_full_RMSE_not_worse, at_least_7_domains_simultaneously_better_than_both, paired_seed_mean_cell_improvement_at_least_055_vs_H_STRONG, paired_seed_mean_cell_improvement_at_least_055_vs_I_H__S_FUSED|
|J_MR|False|4|seed42_vs_H_STRONG_full_MAE_relative_gain_at_least_002, seed42_vs_H_STRONG_near_MAE_harm_at_most_002, seed42_vs_H_STRONG_full_RMSE_not_worse, seed42_vs_I_H__S_FUSED_full_MAE_relative_gain_at_least_002, seed42_vs_I_H__S_FUSED_near_MAE_harm_at_most_002, seed42_vs_I_H__S_FUSED_full_RMSE_not_worse, seed3407_vs_H_STRONG_full_MAE_relative_gain_at_least_002, seed3407_vs_H_STRONG_near_MAE_harm_at_most_002, seed3407_vs_H_STRONG_full_RMSE_not_worse, seed3407_vs_I_H__S_FUSED_full_MAE_relative_gain_at_least_002, seed3407_vs_I_H__S_FUSED_near_MAE_harm_at_most_002, seed3407_vs_I_H__S_FUSED_full_RMSE_not_worse, at_least_7_domains_simultaneously_better_than_both, paired_seed_mean_cell_improvement_at_least_055_vs_I_H__S_FUSED|

共同epoch全程MAE功能差：d_J=-0.001889377，s_J=0.037641301；它们是标量风险差，不是物理损伤或因果贡献分解。

I_MR对I_H仅检验合并M/R输入相对额外H重处理；未分离M和R贡献。J_MR对I_MR改变base的LH/LF目标系数，aux条件hidden在两者都detach；缺少J_H，不能称MR特异反馈。H-only变差也可能来自分工或校准变化，不证明信息消失。

32fold仅含10个独特source来源域，四任务交叠，旧训练/开发暴露完整保留；本轮无inner/outer评估。C是运行容量代理，非统一RPT健康或不可逆退化；未知体系、温度、未来操作与观测协议解释仍不能排除。共享风险不意味着自动抵消。

全部域、任务、种子、窗口、τ记录偏移及支持保存在RESULTS与CSV；τ单点不能代替near窗口，平均bias不等于逐电池水平误差。旧H/Ridge只读既有记录作背景；Ridge没有复制seed，也无新旧模型forward。

评分832个保存预测视图，math.fsum独立复算3194100项，最大绝对差6.821e-13。新stage先通过独立192+64发布屏障，再调用旧目标清单的受限loader；旧barrier不能绕过新屏障。

优势是合法H-only读出、独立优化器、共同epoch功能比较与强H部署门。风险是观测代理、活跃输入/尺度/优化差异、小域及重复开发暴露；保护H本身不构成创新，只胜旧HM也不构成晋级。执行/复算结论以回执为依据；预测功能之外的物理和论文创新主张未获证明。

本轮结束后停止，不自动增臂、增seed、联合微调、设计更大adapter或启动outer。旧STOP_STATIC_REFERENCE_TRANSFER保持；新结果不能归因旧416次失败，也不能把阴性推广为全部VIQ无信息。
