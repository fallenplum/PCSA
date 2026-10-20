# 条件信息核心：独立科学公式与纯函数验收

日期：2026-10-21。审查代码`farasis_capacity_information_core.py` SHA256为`395865547c0c8cdc15f3ae9e064da7b41119c0be6ff523db5a41a5cdb17e0ce1`；测试`test_farasis_capacity_information_core.py`为`d88364d98294497028c3068755aad09a88c7e0d2ae70225033ea6eacce336731`。

**结论：所审核心公式与固定信息协议一致，未发现需要阻止外壳实现的科学问题。** 该核心尚不负责真实数据资格、角色/工件哈希、嵌套分组、候选选择、预算或发布屏障；这些必须由独立外壳继续验收。

本次只读源码及人工数据，独立运行`pytest ... -k 'not test_two_artificial_fits'`：**13 PASS、2项含fit用例deselected，0.31秒**。未读取真实prefix/target，新增sklearn fit、scaler拟合、模型forward和优化器更新均为0。根代理先前2次合成fit不在本次重复执行。

- H不读取RAW值；IT不读取V值，ITV才增加8项V摘要。共同H包含相同RAW存在和各通道有效比例；空通道数值槽0伴随显式有效性，finite/mask/count及时钟边界有guard。
- 30日斜率来自测量时间中心化OLS；测量age为`7-t_last`，可得age由availability offset单独计算。保持及OLS函数输出366日固定网格；OLS为`q_last+slope*(7+h-t_last)`，不把过去测量强制设为Q(c)。
- prefix均值/标准差按拟合侧每电池一份计算，未按未来点重复计算；零标准差置1。Ridge固定时间基及prefix交互，ExtraTrees使用prefix和h/365，均预测相对最近已知容量的残差，无h=0零残差强制。
- 样本权重为`1/(拟合组数×组内有效电池数×该电池未来点数)`，总和1。MAE/MAPE先电池内点平均、组内电池平均、组平均；RMSE先同层级平均MSE再开方。
- scorer仅在冻结网格上插值目标位置，严格`0<h<=365`。level/residual分解以该评分窗口内有符号均值为水平项；distinct measurement times不足2时shape_support为false，不能把数值分解当纵向形状证据。
- 区间按原组的电池配对MAE增益均值重采样，正增益为对照减新组，seed2024、10000次；固定预测、无重拟合，与方法协议的有限解释一致。

外壳仍须验证相同TARGETS工件/支持、唯一unit、固定候选、拟合侧分组和产品冲突；核心的有限数值guard不能替代这些执行身份。优势是计算关系清楚且可用人工算例核验；风险仍是小组数、摘要信息不足和提供容量语义，当前没有任何真实增益或创新结论。
