# N36 physical 与前缀血缘审计

审计基线：`4693f62003df1e5febeaa036e16e584580de3ae0`。本次只读代码与已存在的血缘证据；**调试训练 0，正式训练 0，outer 评分 0**。没有重新开展 415 个电池的收益或幅度相关分析。

**结论：直接字段入口通过；端到端前缀来源未通过本轮硬门槛，R0–R3 均停止在训练之前。** 这是用户要求的“原合同存在疑似未来信息问题则停止”在本轮的执行结果，不是对真实缓存泄漏发生率的认定。

| 输入/统计 | 实际来源与处理 | 判断 |
|---|---|---|
| `physical[:,:,0]` | `soh_input` 的 encoded SOH，经本任务 source-train `physical_mean[0]/physical_std[0]` 标准化 | 末端没有未来标签入口；继承 processed SOH 的上游风险 |
| `physical[:,:,1]` | 历史 `cycle_features` 的 CE 槽，经原统计函数处理后，V4 再置零 | 实际部署数值恒为零 |
| `physical[:,:,2]` | 历史 `cycle_features` 的 EE 槽，经原统计函数处理后，V4 再置零 | 实际部署数值恒为零 |
| `anchor_soh` | 同一个 `soh_input[99]`，未做 source z-score；检查 `cycle_mask[99]` 为真 | 与 physical0 同源；模型输出仅加一次 |
| RAW scaler | 仅 `cycle_curve_data[train_indices]`，按电池、100 个槽、采样点聚合每通道均值/标准差 | 直接统计角色边界通过；不证明这些上游值由因果流程生成 |
| SOH scaler | 仅 source-train 的 `soh_input`；原函数也计算 CE/EE 的独立统计 | 不跨通道混合；归零后的 CE/EE 不传入 SOH 槽 |
| 未来容量/长度/EOL/域身份 | future target/mask 只作监督或评分；`eol_index` 在 N36 batch 弹出；域和电池标识不在四个 forward 实参中 | 无直接部署输入路径；不能消除 SOH 修复的间接未来依赖 |

直接实现链：`scripts/n36_common.py:34–63` → `scripts/n35_common.py:51–66` → `scripts/run_n32_local_cycle_attribution.py:114–121` → `scripts/run_n1a_input_attribution.py:95–119`；统计为 `scripts/run_n1_candidate_screen.py:63–77`。N36 forward 只接收 `curves/physical/mask/anchor`，其 anchor 加法见 `src/models/n36_change_context/model.py:82–89`。历史 A1 使用原 cycle encoder；A2 才替换成局部编码器与 SOH projection，不能将旧 A1/A2 解释为仅输入差分变化。

## 为什么停止全部四臂

1. 现存 loader 从 `processed_SOH` 的同一个 `SOH` 序列生成输入和目标：先 `(SOH-.8)/.2`，再取前100个值作 `soh_input`，整个序列作目标。见 `baselines/BatteryMFormer/data_provider/data_loader_soh_optimized.py:819–887`。canonical 构建器直接复制该前缀，折物化器只添加 split；不会重建其因果来源。见 `scripts/build_paper_canonical_corpus.py:65–98`、`src/paper_bdtf/core.py:66–98`。
2. 已存审计给出可复现的当前 Tongji 函数反例：两个原始 SOH 序列的前100条完全相同，仅 index105 从 `.99` 改为 `.985`，经双侧异常插值后 index99 从 `.99` 变为 `.9877272727`。受影响的正是四臂共用的 SOH 前缀及 anchor，而不只是 RAW。见 `report/research_review_20261017/A_SOURCE_EVIDENCE.json:965–1015`；本次核对外部同根 Tongji 源码 SHA 与该记录一致，`691bccad79dc6b3b40319406b65b429f1278b180c056235a367c5d7f3ff0b615`，对应函数行63–94。
3. 该证据也明确：历史运行仅绑定处理目录的摘要 manifest；当时工作区有未提交改动，没有逐个 raw/processed PKL 与精确执行脚本版本绑定。真实缓存中这种模式是否发生、影响多少电池仍未知。见同 JSON 的 `judgments` 与 `unresolved_chain_edges`。因此，既不能宣布真实缓存全部泄漏，也不能凭末端缓存哈希或 suffix 测试宣布安全。
4. 现有 `tests/test_n36_pairing_and_leakage.py:5–20` 只替换已处理 `soh_trajectory/eol_index`，保留 `soh_input` 不变；这证明目标不直接进入 forward，不能证明改变上游 cutoff 后数据不会改变已处理前缀或 source SOH scaler。source-train 统计也可能继承其 source 电池上游 SOH 修复，角色隔离不足以解决时间血缘问题。

用户冻结旧 L 数据，同时禁止疑似未来信息情况下继续，因此本轮不能通过切换 HCLD C、重做清洗、改变 SOH 定义或仅删除疑似样本来绕过门槛。四臂共享此数据合同，故 32 个正式单元均未启动；不是仅跳过 Tongji inner。

## 保留的适用边界

- 此结论为训练资格判断，**不自动否定历史缓存条件下的配对数值结果**，也不等于证明全部 RAW 无信息。
- 历史队列按前100条可见且存在未来监督纳入（canonical 构建器行65–69）；这是固定 L 队列的选择条件，不作为本轮部署 future-length 特征。新 split 不会消除这些选择条件或历史开发暴露。
- 旧曲线 loader 可将缺少充/放电片段的整圈填零（行475–491）；N36 scaler 无逐点观测掩码，参考差分只用 cycle mask。其真实触发数量未在本次重新测量，不能把全部零曲线或缺失问题写成已核实消除。
- 证据优势：已定位从上游处理序列到两个共享入口（physical0、anchor）的完整代码链，并严格区分直接接口与上游生成。证据风险：尚无锁定缓存逐电池的历史生成回放；合成反例不能估计真实发生率。

对直接入口与共享血缘链的判断置信度为**高**；对实际受影响电池数量与幅度为**未知**。本文件及 JSON 不包含原始数据、真实电池 ID、标签、权重或私人绝对路径。
