# N36 匹配归因：独立停止条件审查

审查日期：2026-10-18。固定基线：`4693f62003df1e5febeaa036e16e584580de3ae0`；分支：`research/n36-mechanism-attribution`。

**审查结论：本次停止符合用户“原合同有疑似未来信息问题则停止相关执行”的硬合同。该判断置信度高；它不构成真实冻结缓存泄漏发生率的证据。** 目前不能开展 R0–R3 的正式归因比较，也不能通过改为 HCLD C、重清洗或删除样本继续使用原 N36 复现的名称。

## 核查范围与依据

本审查独立阅读了 physical/血缘报告、固定版本 N36 forward、原 `fit_stats`、`AttributionDataset`、`N32Dataset`、canonical 与折物化代码，以及历史 `A_DATA_LABEL_AUDIT.md` 和 `A_SOURCE_EVIDENCE.json`。同根外部 Tongji 处理器的当前 SHA256 为 `691bccad79dc6b3b40319406b65b429f1278b180c056235a367c5d7f3ff0b615`，与历史证据一致；该一致性不等于绑定了当时实际执行的处理器版本。

直接入口与上游来源必须分别判断：

- N36 forward 接收 `curves/physical/mask/anchor`；EOL、未来有效长度和域身份没有直接数值输入路径。SOH anchor 在输出只加一次，且取本电池 `soh_input[99]`。直接字段入口的代码级结论成立。
- loader 从同一个 processed SOH 序列产生前缀和轨迹标签；后续 canonical 与 fold 物化没有重建因果前缀。当前上游修复器的双侧插值确实可以将 cutoff 后的值传播至 index99；历史逐点来源及精确执行版本尚未绑定。因此满足“疑似未来信息”的停止条件。
- 所有四臂共同使用该 SOH 的 physical0 与 anchor，不能只停止 R3，或只停止 Tongji inner。source-train-only 的统计角色隔离不能证明 source 电池的输入在上游已经按时间因果生成。

## 独立 CPU 复算

审查者在新的 Python 进程中调用 `scripts/audit_n36_mechanism_preflight.py` 的只读 `audit()`，未调用写入主函数。最终审计脚本 SHA256 为 `0e5541f6d5c42f7bb69c738f676f2eef627cf77a00b5ab90d8886f61d1804377`，与最新 receipt 登记值一致。完整返回对象的规范 JSON 与 `SYNTHETIC_PREFIX_CHECK.json` **精确一致**；其规范 JSON SHA256 为 `5304fd103dac73d5feb2cb27f143f0d37e9c9e106086cde78817378cee324b2a`。环境为 NumPy 1.26.4、PyTorch 2.4.1+cu121，计算设备 CPU。

| 核验 | 独立复算结果 | 解释边界 |
|---|---|---|
| 人工原始 SOH 前100条一致，仅 index105 改值 | 成立 | 人工 SOH 层测试，未重建 RAW V/I/Q |
| 修复后前缀发生变化 | index95–99；index99 从 0.99 到 0.9877272727 | 证明当前函数可达未来依赖 |
| 传播至原统计与数据集定义 | physical0、SOH scaler 和 encoded anchor 均变化 | 使用固定源码 AST 定义，无模块级数据加载副作用 |
| encoded anchor | 0.9499999881 → 0.9386363626 | 编码单位；不是新的真实电池误差 |
| source-train SOH 均值/标准差 | 0.8999998569/0.0540840365 → 0.8998295665/0.0539391376 | 仅两条人工 source-train 样本，不估计真实影响大小 |
| RAW 与 RAW scaler、cycle mask | 均不变 | 对照仅改变 SOH 的上游修复值 |
| 仅修改已经缓存的未来 target/EOL | 前缀输入、anchor、统计不变 | 末端接口通过，不能替代上游时间来源测试 |

`PREFLIGHT_STATUS.json` 的规范 JSON 摘要哈希与 schedule 文件字节哈希均独立核对通过。显式 LF 输出调整后，审查者再次执行只读独立复算并核对最终脚本/receipt 一致性；合成 JSON 与 CSV 均不含 CRLF，schedule 字节 SHA256 为 `eba9ded61648b0c40926afd6fbc4dc8c4b15ad19275429eea3fd2b7d8a69ec98`。`PLANNED_32_UNITS.csv` 恰好包含四个指定任务 × R0–R3 × seed42/3407，无额外单元；全部为 `NOT_STARTED_DATA_GATE_BLOCKED`，更新数和 inner 评估数为0，checkpoint 为 `NOT_CREATED`。这是未启动清单，不是可执行锁或模型结果。

另外独立检验了三种 guard 输入：缺少 eligibility、`training_eligible=False`、以及人为写为 `True`。三种情况均抛出停止异常；最后一种仍因没有本交付所需的验证执行锁而拒绝返回。该 guard 仅属于本次审计交付，未修改或宣称全局封锁历史训练脚本。

最终版本还逐字节核对了用户指定的历史主报告及两个指标 CSV，连同其余固定源码/旧锁共11项身份；未对这些逐电池结果重新作统计分析。独立阅读 `write_legacy_reference()` 和其脱敏输出，确认仅保留旧锁的哈希、数量、训练参数与角色审计，未将其冒充新拟合 scaler 或新的数据安全验收。最终 `tests/test_n36_mechanism_preflight_guard.py` 的三项 CPU 回归测试由审查者重新执行，全部通过、0跳过。只读审阅最终 `README.md` 后，未发现将合成反例扩大为真实发生率、将未启动训练写成完成或将本次结论写成机制有效性的表述。

## 优势、风险与未测事项

**优势：** 证据从可达上游反例连到原 SOH scaler、physical0 和 anchor；同时保留末端 suffix 控制，避免把两个层级混为一谈。审计脚本没有训练入口，未生成模型权重或虚假的执行锁。

**风险与限制：** 没有读取真实 NPZ/PKL 数组，也没有回放真实电池的生成路径；实际是否触发、涉及多少电池及真实幅度仍未知。没有证明所有历史 N36 数值无效，不能从本审查推断 RAW 无信息、自相对表示无效或编码器替换有益。新四臂参数/初始化匹配、真实缺失 mask、梯度路径、checkpoint 恢复、独立指标复算与 donor 诊断均未验收，应继续列为未执行。

本独立审查产生的训练、优化器更新、模型构建、inner/outer 评分均为0；没有重复 415 个电池的统计审计。**停止归档可以交付；正式机制结论不能交付。** 下一步网络设计尚缺本轮匹配结果支持，本审查不建议据此新增训练矩阵。
