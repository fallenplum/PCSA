# 评分合同与目标支持的区别

所有表使用同一现存预测、canonical坐标、原编码标签。先按`native_y = 0.8 + 0.2 * encoded_y`反变换，`native_error = 0.2 * (encoded_prediction - encoded_y)`。0.8是编码常数，不是百分比误差分母下限。

|表|支持|MAPE分母|MAE/RMSE支持|
|---|---|---|---|
|L|原bridge mask|`max(abs(native_y),1e-6)`|原bridge mask|
|L0|原mask且`native_y>0.01`|`max(native_y,0.01)`|同一个L0 mask|
|V|原mask且容量supported|严格正值子支持的原`native_y`|全部V，包括非正数；另披露覆盖|
|U|原mask且容量uncertain|严格正值子支持的原`native_y`|全部U；不混入V|

L是原预登记合同，继续保留原NO-GO。[原bridge实际评分实现](https://github.com/fallenplum/PCSA/blob/8a1cf83c795ce5bf89fb33e8103f6f4a7ebc1780/scripts/causal_delta_bridge/metrics.py)使用该epsilon规则；上轮任务书明确授权了此规则，不能归因为执行者擅改。

L0重放[固定旧N36独立finalizer](https://github.com/fallenplum/PCSA/blob/f3527acbb669b2a9566500cbe1f45afd97535f03/scripts/finalize_n36_mechanism_attribution.py)的点过滤与误差公式。旧正式评估链也过滤`decoded_target>0.01`。旧独立summary在多源域source场景下，MAPE等域而MAE/RMSE按电池平均；本次L0主诊断明确统一为电池→域→seed，而不是冒充整个旧summary流程。最终四inner每context只有一个域，因此其域/seed宏聚合可直接对齐。

**L0不能替代容量来源核验。**无容量观测却复制成正数的加工目标仍能通过`>0.01`过滤。V也不重建或校正processed数值，不把未知加工来源提升为认证SOH；容量支持与目标值历史来源是不同字段。

V与L0删去的点不同，域内电池均值的分母也会变化。原零点加法贡献分析使用旧分母，本轮V/L0各按自己的支持重新归一化，两者不能混称同一结果。MAE避免零分母，但仍可能被无效标签污染，因此同时修订观测支持，而非只换指标。

四个inner域与各seed保留明确计数；source-validation单独保留各source域及任务，没有重新选checkpoint或alpha。V/U覆盖变化、同电池B_joint与2000次域内配对电池bootstrap见敏感性文件；域/seed开发暴露不因重评分消失。
