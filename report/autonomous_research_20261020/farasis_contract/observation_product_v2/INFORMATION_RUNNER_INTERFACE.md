# 容量观测产品 v2：信息实验入口实现边界

本文件记录条件式后继入口的工程实现与人工验收，不是实数据信息增量结果。原信息计划永不启动；新入口继承同一累计最多192次实际拟合分配，不新增另一份192次预算。旧产品STOP、首版技术FAILED、旧源码与原始32例制品均保留。

## 与原入口的差异

- 新入口为 `scripts/run_farasis_capacity_observation_information.py`，私有目录末段为 `provided_capacity_observation_information_v2`，公开目录末段为 `farasis_capacity_observation_information_v2`。
- 产品资格改为新 `qualify_farasis_capacity_observations` 的实际PASS证书。原STOP、首版FAILED、技术v2 EMPTY以及相关执行身份通过证书和证据哈希冻结；只有准备锁、没有实际证明不能建立信息锁。
- prepare和每次加载执行锁前，均检查旧信息目录没有正式LOCK及单元TRAINING_LEDGER；一旦出现即阻断。不会继续旧计划或自动执行资格/原始读取。
- 旧core验收里的726历史协议哈希保持不动；新入口验收单独绑定当前fa9协议。实际合成人工拟合记账仍为core历史2次、新入口0次，阶段2/16。
- 其余特征、固定日历网格、候选、分组、尺度拟合、损失、选模、预测重放、评分及事前门槛继承旧算法。函数AST对比共18个同名节点完全相同；改变的8个节点为身份/验收/资格绑定、prepare、加载、结果元数据和CLI。prepare/加载新增guard与元数据，score仅新增namespace和累计预算元数据。

## 数据与执行接口

CLI仍为 `prepare`、`run-next`、`score`。prepare只读取旧输入及已有DONE支持计数，不解码TARGETS；不拟合。每个单元先完整核验锁及资格证据的字节身份；仅该单元拟合侧的TARGETS可以被解码。冻结资格复核不重新运行资格，也不解码RAW_CELL_EVIDENCE。公开只含匿名元数据及哈希，不写私有证据值或绝对路径。

12个固定arm×fold单元，每个15次内层候选拟合加1次重拟合，累计192次。失败保留claim/HALT且无自动retry。全部冻结网格及12张回执完成、屏障发布证明通过后，score才能读取全体保存标签；scorer不拟合、不加载模型预测。held-out source标签可合法用于其他OOF折的训练，不能称全局标签盲或独立外部测试。

## 人工验收

2026-10-21运行新人工suite：16/16 PASS，1.509秒；`core.fit`被fake estimator替换，实际sklearn拟合0，fake调用16，模型恢复重放16。涵盖目标读取角色守卫、H不读RAW、12单元/192上限、原锁/账本阻断、缺少实际技术证明阻断、仅哈希冻结证据、16拟合及恢复清单、无自动重试、评分前发布屏障、零对照风险未决、各窗口独立去均值。测试只读代码/人工文件，不读取真实TARGETS、Arrow或工作簿，不调用真实prepare或Git。随后仅核对人工验收JSON绑定，结果为PASS，实际拟合总量仍2/16。

优势是科学计算路径与旧方案保持一致，产品语义修正有单独技术证据和资格链；风险是它仍是有限历史/电流温度/电压摘要间的条件信息比较，正结果不等于认证SOH、在线发布时间或给定全部设计信息后的健康机制。16项人工测试只支持受测工程路径，不替代正式执行、数值独立复算或数据外推证据。

本次仅交付实现与验收；实际新信息锁、训练清单和192次拟合尚未由本代理生成或启动。下一步由根代理独立审查、冻结并发布后决定执行。

## 身份

| 文件 | SHA-256 |
| --- | --- |
| `scripts/run_farasis_capacity_observation_information.py` | `dd9d893b48057895614050d99043980da6449a440fb7073e0b64cfdf16e880c3` |
| `tests/test_farasis_capacity_observation_information_runner.py` | `81c8b838f2a8636a262d7c281ea2b319e31e3b4ff6d7053bcc122804c75152a9` |
| `report/autonomous_research_20261020/farasis_contract/observation_product_v2/INFORMATION_PROTOCOL.md` | `fa9d624961089d194b80527820dc5fb9644114394be4fcf95ea37daac23d915a` |
| `report/autonomous_research_20261020/farasis_contract/observation_product_v2/INFORMATION_RUNNER_ACCEPTANCE.json` | `c4efa9ca7d44f245718949d84bf0cb7dd745cc392acf4a1a57f347599278db69` |

AST完全相同节点：`InformationBlocked`, `sha`, `read_json`, `write_json`, `artifact_path`, `verify_artifacts`, `group_order`, `exclusive`, `PrefixStore`, `verify_prefix_stage`, `features_for`, `fitting_cells`, `save_and_replay`, `public_unit_receipt`, `verify_completed`, `prediction_barrier`, `run_next`, `verify_publication`。
