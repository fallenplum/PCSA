# HCLD C-v1 实际数据规则

规则在训练与inner评分前固定，遵循01_STUDY_AND_DATA.md。
BatteryLife PKL是提供的数据产品，不声称仪器级原始实测。whole pickle反序列化读取未来字节；
计算依赖由先切前100记录的独立函数、逐点来源trace与固定真实干预检查限定。
不认证未知上游仪器处理，不将有限检查解释为全部第三方流程安全。

SOH=max(该记录所有有限、非负Qd)/(静态额定Ah容量*静态DoD)。
Qd含非有限/负值、max<=0、SOH<=0.01均使该记录不合法；前100任一不合法则排除，
不插补、不换锚、不按SOH上限/末端SOH/EOL/误差删电池。
RWTH所查metadata=1.85Ah，与现有BatteryLife data_loader.py显式1.85一致，不额外覆盖。
预测坐标为保留记录序号；分别保存原cycle_number和记录起始time，不冒充等效全循环。

RAW以nominal_Ah*0.01A（0.01C）为符号阈值分charge/discharge，保留V/A/Ah幅值。
每记录每phase沿时间等距150点；只在原索引相邻、同phase、共同VIQ有限、V>0、Q>=0、
时间严格递增段内线性插值。rest、缺值、重复/倒序时间均断段；dt大于该phase相邻合法
正dt中位数10倍亦断段。不得跨段/跨phase补值。phase网格端点为第一/最后合法点；
全局端点逆序令该phase缺失。单点只支持精确同时间网格。保存left/right源索引、weight、time。
VIQ共用point_valid；observed沿channel广播，coverage为每10点patch有效比例。
无效值算术前清零；不从零值推断mask，不为quality变化伪造缺失。

每task仅source-train拟合SOH实值全部100点的单一mean/std，和RAW每phase/channel在
全部合法前缀点的mean/std（总体std，floor=1e-6）。所有模型同cohort/scaler。
z=(SOH-0.8)/0.2用于target/anchor；anchor不做source zscore。
target只取逐记录实际合法SOH>0.01，不平滑/插补/外推；最后支持点不是认证EOL，
未知终止原因不标右删失。cohort仅prefix合法性；即便未来无支持也保留ID并明确报告。

train/val可以构建实际监督；inner_prefix绝不含target/mask/长度/EOL。
56个source selected及其hash全部封存后，独立函数才构建本task inner future。
同电池在不同历史task可能有不同角色；逐task/role记录合法source曝光，不声称新盲测。
本轮仅重建旧登记ID，不自动补入登记外电池；旧ID形成中的历史筛选/开发暴露不会被C版本抹去。
原始PKL、ID表、逐点trace、派生数组均只保留私密忽略目录，Git仅匿名计数与哈希。

```json
{
  "version": "hcld_causal_v1_rules_20261018_01",
  "history_records": 100,
  "phase_points": 150,
  "soh": "max(all finite nonnegative record Qd)/(static nominal_Ah*static DoD)",
  "soh_acceptance": "all first100 record values finite and >0.01; no upper SOH filter",
  "capacity_overrides": {},
  "current_unit": "A",
  "current_threshold_C": 0.01,
  "voltage_unit": "V",
  "capacity_unit": "Ah",
  "time_unit": "s",
  "phase_rule": "charge I>nominal_Ah*.01A; discharge I<-nominal_Ah*.01A; rest excluded",
  "raw_valid": "time,V,I,Qphase finite; V>0; Qphase>=0; correct phase sign",
  "time_rule": "original record order; strictly increasing runs; no cross-run interpolation",
  "gap_rule": "break when dt>10*median positive dt of adjacent valid same-phase source points",
  "duplicate_time": "break run at nonpositive dt; never sort or merge across record order",
  "resampling": "linear at150 evenly spaced times from first to last valid phase sample; no extrapolation",
  "singleton": "only exact-time grid hits are valid; all other points missing",
  "point_mask": "common to V,I,Q; true only with an explicit supporting source point/bracket",
  "scaling": "source-train pooled real SOH scalar and per-phase/channel VIQ affine mean/std; floor1e-6",
  "targets": "same record-local SOH at retained ordinal index0..4999; valid realSOH>0.01; no repair/tail",
  "endpoint": "last actual accepted record label; termination reason unknown; not certified EOL",
  "legacy_labels_used": false,
  "whole_pickle_future_bytes_deserialised": true
}
```
