# 首次 held 统一评分前：聚合与门槛只读核对

2026-10-23。此文是执行中新增、**不改动或替代原锁**的方法审查。只读取下列两份源码、原协议及锁前方法评议；未读取任何真实预测、标签、逐电池记录或 source/held 风险，未运行拟合、模型、评分、测试或 Git 操作。

**结论：在本次四文件静态范围内，未发现需要阻断首次 held 统一评分的聚合或门槛错配。** 这是代码与协议一致性判断，不是实际数据支持、运行成功或结果正确的认证。

|核对项|源码位置与判断|
|---|---|
|主风险权重|`reference_transfer_analysis.py:141–169` 先在每个 fold/group/seed 内平均有支持的电池风险，再依次平均任务内域折、任务和种子，符合 `PROTOCOL.md:47`。每任务恰八个不同域由输入校验约束。两种子共有同一配对支持，因此这些均值与先对每电池平均种子风险等价。没有平均种子预测来生成新的 ensemble 风险。|
|RIDGE 没有伪种子|`analysis:153,194,241–243` 对 RIDGE 仅使用 `None` 一份风险；288 个记录含256个神经记录和32个 selected Ridge 记录。与神经每个种子的比较可以复用这份确定性对照，但不是多一次拟合或新增独立电池。实际160次网格拟合由 `finalize_reference_transfer.py:81–91,105` 的416总次数校核另行约束。|
|逐电池改善比例|`analysis:185–205` 在同 fold/ID 内先求两个种子的 MAE 均值，再取严格改善指示；平局不改善。比例先折内电池平均，再折和任务等权，不以大域电池数或种子数扩大权重。`improved_battery_occurrences / paired_battery_occurrences` 是描述计数，不能替代用于 gate 的 `fraction_task_fold_equal`。|
|域方向与重复暴露|`analysis:147–169,237–258` 在指定域内平均其重复任务与种子风险后，才计十个不同域的方向；没有把32折当32独立域。支持输出区分 battery occurrences 和 distinct batteries。跨任务重复同一电池仍是重复开发暴露，不提供新的独立泛化样本；本实现不生成 CI。|
|主比较与共同 gate|`analysis:260–279` 对应 `PROTOCOL.md:53–58`：HMR 对 HM 主 MAE 相对改善≥3%；两种子总体各正；≥3/4任务、≥6/10域方向正；先平均种子风险的电池改善比例≥.55；全程严格胜 H/H_STRONG/RIDGE；near 对 HM/H_STRONG/RIDGE 各最多5%恶化；主/near 每折均有支持。没有以 tau、最好域或某个种子替代这些共同要求。|
|固定窗与 τ 支持|`analysis:18–22` 与 `finalizer:41–45,53–66` 使用原窗及单点 `[99+τ,100+τ)`，τ∈{50,100,200,400}；这是记录偏移。评分为原 mask 且目标实际比例>.01，排除前100记录。无支持的电池/窗口保留，不补点或改成最近有效位置；只有有支持风险进入该窗均值，实际支持须同时报告。不同 τ 的支持可以不同，不能把其均值变化直接当作同一队列的时距效应。|
|身份、配对与屏障|`finalizer:75–115,158–186` 在 held 标签 API 前核全部288单元/416拟合、每份 receipt/预测身份、共同初值与共有 epoch 的随机顺序及监督数；每折随后复用同一个 held target/mask 对九份预测评分，并核 ID/域顺序。分析模块只认证配对行及支持数，未把这些行升级为逐点 mask 证明。|

优势是权重、信息比较、强 H 对照及 near 风险在首次评分前固定，且重复任务和种子没有被当作独立重复。限制有三点：

1. **宏 RMSE 是电池 RMSE 经同一层级的均值**（`analysis:293`），不是宏 MSE 开方；两者不能互换。窗口的 `level_mse` 沿用该电池全程 bias，必须与 `residual_mse` 和 cross-term 一起解释（`finalizer:51–66`），不能叫独立的窗口形状分解。
2. 最终器的 `math.fsum` 核查针对保存数组上的逐电池指标（`finalizer:37–72`）；本次未执行它，也未把它称为独立的聚合/gate 第二实现。屏障函数中的实际回执、文件和支持是否合格，要由未来正式执行证明。
3. 原 frozen finalizer 的报告执行句（`finalizer:135`）只写最终失败/未启动/重试为零。已登记 I/O 中断应通过独立恢复 driver 的工程上下文一并披露；此文不改 frozen 科学聚合，也不将同一 fit 的登记续段藏成从未中断。HMR 即使通过，也仅是已暴露 source 内的本表示资格，不能证明 R 是个体退化状态或排除协议代理、活跃参数和优化解释。

静态一致性判断置信度：高。实际风险、收益和支持充足性：本次未查看，不作判断。没有提出新增拟合、调整阈值、外部测试或新网络。

## 审查快照 SHA256

|文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/reference_transfer_analysis.py`|`daddb7df1bc1062b6b2ee0aec2ad328631e6e1e70deb81b48ed38e84da4d73b4`|
|`scripts/autonomous_research_20261020/finalize_reference_transfer.py`|`8e09d26f4570912f0d265e7976be3a261e0c7ec7fbb67d6e7e4b779439099478`|
|`report/autonomous_research_20261020/reference_transfer_v1/PROTOCOL.md`|`7aa2f3c9991ee33c0834a1264aa4ad21140f87afeecbfd5706a12eab78db1aa4`|
|`report/autonomous_research_20261020/reference_transfer_v1/METHOD_PROTOCOL_REVIEW.md`|`290537edaf125ffd3e02c319177c849a260f7fca2b5d52b068c150c887c1fba0`|
