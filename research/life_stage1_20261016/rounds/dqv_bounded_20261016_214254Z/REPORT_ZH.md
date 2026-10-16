# ΔQ(V)固定30条小实验：INFEASIBLE与停止回执

**首个HUST输入实体的第10条保留观测触发0.146 V > 0.010 V冻结非单调门槛。立即停止；29实体未检查，0真实fit、0候选Y读取、0评分。** 仅否决本候选当前固定设计的可检验性，不否证物理电压坐标方法，不是性能负结果。该候选保持停止，不放宽阈值、不换记录/阶段、不继续剩余29条、不自动开展后续实验。

## 固定合同与边界

完整机器合同：[FROZEN_PROTOCOL.json](FROZEN_PROTOCOL.json)。固定既有HUST/RWTH/Stanford_2各10实体，输入仅前100条，目标仍Q200/Q100，曲线只取第10与100条。所有记录均已曝光开发数据，不是新的独立确认集。记录序号不认证为物理循环。

CALCE排除是本候选新预注册、此次审查批准的数量/角色规则，**不是此前已冻结的排除**：缓存数量5不足该每源支持/偶数交换角色设计；没有使用多段放电统计、容量结局或本候选Y决定排除。固定30不替换，最低30可用且至少3来源各8。因此首个失败后剩余最多29，即使全通过也达不到固定总数门槛。

预定仅A=100维容量比历史、B=A+16维物理电压差分、C=A+同窗口16维采样序号差分、D=A+同来源近容量前缀交换差分。两层电压区间、尺度分别只在inner-fit/outer-train拟合；validation只选alpha，held源只评分。标签权限按fold隔离；轮换LODO时同实体Y可在其它fold训练出现，不宣称全局外层Y从未读取。

每源固定6/4内层fit/validation；alpha仅{0.1,1,10,100}，上限48次内层+12次最终refit=60次CPU单线程Ridge fit。所有X门槛必须先通过，任一失败即停止且不读候选Y。INFEASIBLE不是性能NO_GO。

## 实际输入检查

| 项目 | 实际数量或状态 |
|---|---|
| 固定候选实体 | 30 |
| 尝试实体 | 1，HUST；完整输入门槛通过0 |
| 未检查实体 | 29：HUST9、RWTH10、Stanford_2 10 |
| 只读打开raw | 1文件，解码其前100条保留记录 |
| 前100条容量最大值/可见Q100 | 曲线检查前通过 |
| 严格曲线提取尝试 | 1次，第10条观测；未通过 |
| 第100条严格曲线检查 | 未执行；在前缀读取时捕获，未进入网格或差分 |
| 16维模型特征/训练网格/交换 | 未生成/未执行 |
| 候选Y缓存读取/held评分 | 0/0 |
| 真实Ridge fits | 0/60 |

失败按原始顺序计算`e_j=V_j-min(V_0..V_j)`，最大值0.1459999999999999 V，显示为0.146 V。该第10条在单位、通道对齐/有限性、时间顺序、单个负电流run、至少32点、容量非负非递减及阶段最大Q一致性检查之后，于最大上行偏离门槛失败。没有排序、平滑、重选阶段或更换容差以消除偏离，不推断其电化学原因、传感器问题或整个来源质量。

没有检查其余29实体、共同电压支持或交换可行性，不能说它们失败。不能将“已检查1实体并失败”写成“30条全失败”或“35条均不可用”。

前缀VM共读取3,605,142序列化字节。pickle frame可能预取后续字节；这里只声称记录解码停止于100，不声称操作系统从未读入后续帧字节。第101及以后记录未作为输入解码，未读取本候选第200条Q或Y缓存。唯一打开raw的size/mtime前后保持一致。

## 合成验证与冻结

最终42/42合成测试通过，覆盖单位/形状、放电分段、容量计数器、单调首次下穿、重复电压、train-only网格、禁止外推、角色内交换、label白名单、尺度/alpha/Ridge代数、48+12计数和第61次fit拒绝、全部性能门、prefix解码停止。测试源码：[test_contracts.py](test_contracts.py)。

首次42项中有1项测试期望将电压L→U顺序与放电序号U→L顺序误作相同；真实读取前改为合成线性曲线反序相等。提取实现和科学规则没有改变。两次共84次测试调用、42项独立测试、2次虚构数组Ridge代数单元调用；不是真实候选fits。最终合成主体0.034459秒，两次合计0.340281秒。

合成通过后、真实读取前冻结7个原始文件，真实run仅启动1次，执行后7文件哈希均不变。下表仅为本发布包的**公开代码/协议**完整性值，完全不含私有输入文件指纹。

| 原样公开文件 | SHA256（代码/协议） |
|---|---|
| dqv_core.py | `c45680bc9adb472889a22933a87f205da14d24c6182d7a5d2ead2a0d69e031ef` |
| prefix_reader.py | `5d2578b34d680cbc49150c589b94eb3a74e8f780250ec23cc2943a8668f026dc` |
| run_experiment.py | `da6891de224343d9d561bbd239f3a070ab07e7771372e8a6992855bb7b482d68` |
| test_contracts.py | `34f94e8d6ca071ee496a66284d7e32123b42fab6c119dbcfd96252d00bdc5f23` |
| FROZEN_PROTOCOL.json | `d38324233d47c537b0dea1461b1254d596e773bdaa2fe87045c98cc717076ba4` |

## 未评估的性能与成本

HUST、RWTH、Stanford_2的A/B/C/D均未拟合或评分；MAE/RMSE/bias无数值。A−B、C−B、D−B的`max(0.002,5%比较分支MAE)`收益门、至少2/3来源改善、单源恶化≤0.005及RMSE不恶化门均为**NOT_EVALUATED**，没有填零分或记作性能失败。未计算p值/CI，不与旧N30/N43或其它任务混排。

真实输入检查主体wall 0.094212秒、进程CPU 0.093750秒，CPU线程环境1、GPU0。Python 3.13.3、NumPy 2.2.4。计时排除解释器启动、写代码和准备协议的时间；没有观测到费用金额，不虚构。旧实验重跑、旧数据/N46写入均0，无权限阻塞。最终化与发布均未重读raw或候选标签。

## 精简发布范围与验证入口

本目录仅6个必要文件：4份原样冻结源码、1份原样冻结机器协议、本文（聚合报告+完成摘要）。没有原始数据、真实实体身份、私有绝对路径、输入快照/指纹清单、权重或逐项运行日志。

只有NumPy与Python即可在独立临时目录执行合成测试：

```text
python test_contracts.py
```

该命令只执行虚构数组合同并生成新的本地测试回执，不读私有输入或运行真实候选。真实runner保留对原始本地冻结回执、合成回执及私有输入计划的校验，精简公开包不含这些私有运行配置；**发布不是重新运行授权，本候选已停止**。不为使公开包直接重跑而补造输入配置或删除门禁。

下列为科学执行完成时的原聚合摘要。其`publication`值描述当时尚未发布；本次经新授权发布这一精简审查包，未重跑科学执行。发布后的commit与读回证据另由研究状态索引和本地发布回执记录。

```json
{
  "decision": "INFEASIBLE",
  "fixed_entities": 30,
  "input_entities_attempted": 1,
  "input_entities_passed": 0,
  "raw_files_opened": 1,
  "decoded_retained_records": 100,
  "maximum_decoded_per_entity": 100,
  "serialized_bytes_read": 3605142,
  "curve_observations_attempted": 1,
  "curve_observations_passed": 0,
  "source_stat_changed_entities": 0,
  "layer_attempts": 0,
  "layer_grid_coverage_passes": 0,
  "role_matching_attempts": 0,
  "role_matching_passes": 0,
  "pair_strength_checks_passed": 0,
  "actual_Ridge_fits": 0,
  "candidate_label_file_reads": 0,
  "held_scoring_entities": 0,
  "failure": {
    "code": "NONMONOTONE_EXCURSION",
    "details": {
      "maximum_upward_excursion_V": 0.1459999999999999
    }
  },
  "failure_source": "HUST",
  "finished_utc": "2026-10-16T21:47:45.485982+00:00",
  "wall_time_seconds": 0.0942122999986168,
  "process_CPU_seconds": 0.09375,
  "input_entities_not_checked": 29,
  "CPU_threads": 1,
  "GPU": false,
  "models_or_weights_loaded": 0,
  "neural_training": 0,
  "old_experiments_rerun": 0,
  "old_data_or_N46_writes": 0,
  "source_stat_unchanged_for_opened_files": true,
  "publication": "NOT_ATTEMPTED_LOCAL_REVIEW_ONLY",
  "Python": "3.13.3",
  "NumPy": "2.2.4",
  "feasibility_is_not_a_performance_result": true,
  "power_or_independent_confirmation_claim": false
}
```

scalar-wave NO_GO、N46 STOP_PRIMARY、raw-only歧义候选停止、工况STOP_CANDIDATE_NO_EXPANSION均继续有效。本轮只结束固定设计的可检验性检查，没有得到四分支性能结果。
