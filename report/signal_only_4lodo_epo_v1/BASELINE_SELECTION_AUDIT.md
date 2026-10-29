# 六个历史基线与本轮 source 选模身份

本核查追踪基点仓库的真实执行代码，而非仅阅读报告中的“best validation”文字。它不启动旧基线重训，不把不同训练输入、缓存版本或支持规则下的历史成绩合成公平主表。

## 已核实的调用链

1. `scripts/run_selected_baselines_local.py` 的 `cell_command` 与 `scripts/run_server_reference_baselines_108.py` 的 `command_for` 均调用 `scripts/run_paper_cell.py`。
2. `run_paper_cell.py` 的 `baseline_command` 调用仓库内 `baselines/BatteryMFormer/run_main.py`，设置 `input_mode=current_voltage`、`early_cycle_threshold=100`、`pred_len=5000`、`corpus_path` 和 `seal_test_during_training`。这条入口涵盖六个模型；不能误查另一个BatteryLife仓库的同名文件后当作本轮基点。
3. `data_provider/corpus_dataset.py` 在没有传入 `prefixes` 时，默认对每电池建立K=1..max_prefix上下文，max_prefix≤100。该基线命令没有指定 `prefixes=[100]`。所以“early_cycle_threshold=100”不代表验证器只评K100。
4. `run_main.py` 的 `vali_model` 调用 `utils/streaming_metrics.py`，累计所有验证样本的APE总和与有效MAPE点数，最终 `100×APE_SUM/APE_COUNT`；这是全支持点加权，而非逐电池或来源等权macro。
5. `run_main.py` 将该 `val_mape` 传给 `EarlyStopping`。`utils/tools.py` 默认delta0，持平进入保存/重置counter分支；它与严格改善、最早持平checkpoint的规则不同。

以上结论针对可读、固定基点的执行路径。远端历史运行工件若使用另一代码版本，仍须按其执行身份核对，不能仅凭相同文件名断言字节级完全相同。

## 本轮冻结的最小适配

| 项目 | 历史基线继承代码 | 本轮新神经与Ridge |
|---|---|---|
| encoder信息 | 部分模型读SOH/cycle_features，旧曲线处理 | 合法前100条VIQ及继承支持 |
| 验证context | 默认K1..100 | 固定K100 |
| 选模聚合 | 全上下文、全合法点加权native MAPE | K100全合法点加权native MAPE |
| 神经持平与早停 | 持平可保存并重置counter | 改善>1e-12才保存，持平保留最早；patience50 |
| Ridge并列alpha | 不适用 | 距最小point MAPE≤1e-12取较大alpha |
| 主结果/资源门槛 | 历史表另有K100重聚合 | 逐电池→来源等权macro，四context再等权；同时保留point MAPE |
| 目标支持 | 原连续评分支持 | 原坐标/标签不变，交冻结容量观测state1 |

本轮不为了复制旧K1..100选模而改变严格K100任务，也不静默称新macro权重就是旧baseline选模。所有新控制统一遵循相同的K100点加权source选择；目标评分不参与选择，历史目标曝光仍披露。输入与支持不等价的旧结果只作历史参考，严格适配成本另列。

## 研究含义

优势是查明并冻结了实际选模风险，避免报告口径与训练实现混淆。风险是点加权选模偏向长支持电池，而主结果来源等权；因此必须同时报告两个聚合及各域/近远端，不能从一个均值替代另一个。此审查对代码路径和聚合定义置信度高；没有由此证明历史checkpoint在本轮新协议下仍最优。
