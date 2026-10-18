# N36 自相对曲线信息与编码器贡献：前置审计停止报告

> 后续回顾性实验已完成：原 L、Tongji、四臂及32次预算全部保留；正式完成32、失败0、未启动0、调试更新0。结果见 [RETROSPECTIVE_REPORT.md](RETROSPECTIVE_REPORT.md)，归因边界和反例见 [INDEPENDENT_RETROSPECTIVE_REVIEW.md](INDEPENDENT_RETROSPECTIVE_REVIEW.md)，执行合同见 [RETROSPECTIVE_PROTOCOL.md](RETROSPECTIVE_PROTOCOL.md)。以下保留首次停止归档（原提交8f3e0a0e）的证据和局限；回顾性完成不等于前缀因果性通过，不假定共同风险抵消，也未启动第二步。

日期：2026-10-18。基线：`4693f62003df1e5febeaa036e16e584580de3ae0`。独立分支：`research/n36-mechanism-attribution`。

**本轮状态为 `BLOCKED_SUSPECTED_UPSTREAM_FUTURE_DEPENDENCY_BEFORE_TRAINING`。完成了代码合同核查和合成前缀检验，没有完成四臂归因实验。** 用户明确要求：“若原合同有实质性不一致或疑似未来信息问题，记录具体字段和证据，停止相关执行”。本报告执行该停止条款；没有擅自更改原 L 数据、改成 HCLD C、清洗或删减样本后继续训练。

## 1. 实际工作量

| 项目 | 数量/状态 |
|---|---:|
| 指定正式单元 | 32 |
| 正式启动 / 完成 / 训练失败 | 0 / 0 / 0 |
| 正式未启动 | 32，全部因数据门槛未通过 |
| 调试任务 / 优化器更新 | 0 / 0；R0、R1、R2、R3 各 0 |
| 新模型构造 / checkpoint / 预测产物 | 0 / 0 / 0 |
| 新 inner / outer 评估 | 0 / 0 |
| 新 RAW 错配诊断 | 0 |
| CPU 安全回归测试 | 3 项通过，0 项跳过 |

32 个未启动单元逐项保存于 [PLANNED_32_UNITS.csv](PLANNED_32_UNITS.csv)，严格为四任务×四臂×seed 42/3407。`outer_*` 仅保留任务标识，没有运行 outer。正式训练失败数为 0 与“前置数据门槛未通过”并不矛盾：没有任何 fit 开始。seed2024 未重训、未纳入新匹配统计。未重做历史 415 个逐电池配对、幅度相关或固定距离审计。

## 2. 停止的具体证据

四臂共同的数值入口为：

- `physical[:,:,0]`：`soh_input` 的 encoded SOH，经对应任务 source-train SOH 均值/标准差处理。
- `anchor_soh`：本电池同一 `soh_input[99]`，未做 source z-score；要求第 100 槽有效，forward 只加一次。
- `physical[:,:,1:3]`：历史 CE/EE 槽在 V4 中标准化后归零。EOL、寿命、未来有效长度和数据集身份没有作为这些四臂的直接 forward 参数。

直接字段边界的静态核对通过，**不能消除 SOH 上游修复的时间依赖**。当前 Tongji 上游异常修复函数向后查找恢复点，并用恢复点插值之前的 SOH。历史执行的精确脚本、raw/processed 文件对应关系和逐点修复来源未完整绑定；当前脚本 SHA 与基线中的既有审计记录一致，但这不是历史执行版本的证明。

本次在 CPU 上重新运行了 hash 绑定的实际函数，并将结果送入从固定代码 AST 提取的 `fit_stats`、`AttributionDataset`、`N32Dataset`，不启动这些模块顶层的数据加载器：

| 合成检验 | 实际结果 |
|---|---|
| 两条修复前 SOH 序列的前 100 条 | 完全相同 |
| 唯一修改 | 第 106 条，即零基 index105：0.99 → 0.985 |
| 修复后变化的前缀位置 | 第 96–100 条，即 index95–99 |
| 修复后的第 100 条 SOH | 0.99 → 0.9877272727272727 |
| source-train physical SOH 均值 / 标准差 | 均发生变化 |
| physical0 / encoded anchor | 均发生变化 |
| RAW 曲线、RAW scaler、cycle mask | 保持不变 |
| 仅修改已缓存 future target / EOL 的控制 | physical、anchor 和 scaler 保持不变 |

最后一项只能说明末端接口不直接读取 future target，不能检验生成 `soh_input` 的过程。旧 suffix 测试也有这一范围限制。

**这是一条可达的上游未来依赖反例，不是实际冻结缓存的泄漏发生率调查。** 人工输入从“修复前 SOH 序列”开始，没有从原始 V/I/Q 重建容量、逐点回放真实电池，也没有证明真实缓存中哪一块电池受到影响。相关判断置信度：代码可达性与共享入口为高；实际发生率和收益受影响程度未知。

四臂都依赖该 SOH 前缀及 anchor，source-train 的 SOH scaler 也可能继承其训练电池的上游处理。因此不能只停 R3 或只跳过 Tongji inner。详见 [PHYSICAL_AND_LINEAGE_AUDIT.md](PHYSICAL_AND_LINEAGE_AUDIT.md)、[SYNTHETIC_PREFIX_CHECK.json](SYNTHETIC_PREFIX_CHECK.json) 和 [INDEPENDENT_REVIEW.md](INDEPENDENT_REVIEW.md)。

## 3. 原实现核对结果及尚未验收事项

实际原合同为 AdamW、lr `3e-4`、weight_decay `1e-4`、batch32、最多40 epoch、patience10、clip1；CUDA 使用 fp16 autocast/GradScaler。A1/A2 的损失是有效 query 元素的 masked MSE，没有新增正则或时段均衡损失；source-validation 全轨迹等域 MAPE 严格下降才替换 checkpoint。主干为 d_model128、4 层 history block、8 heads、hidden256、dropout0.1。

参考计算确为先按 source-train 统计标准化 RAW，再取固定最早五槽、带 mask 的 25/75 winsorized 均值，随后计算 delta；没有第二套 delta z-score。A1 保留原 cycle encoder，A2 使用不同的局部编码器与 SOH projection。A2 的零 context 仍经过完整带参数支路，不能称为没有支路参数。

另发现原 `run_n36_batch.py` 每个 fit 选权重后立即评估 inner；该 runner 不能直接满足本轮“全部 32 次 source 训练完成后统一 inner”的屏障。它没有被启动或修改。旧顶层 N1 配置文案仍写绝对无 anchor，而 N36 实际 override forward 加 anchor；本报告以实际执行代码为准，记录了文案差异。

以下均未冒充完成：新 R1/R2/R3 的逐 tensor 初始化一致性、四臂真实输入/目标/评分支持一致性、非零输入影响、梯度路径、checkpoint 恢复及独立指标复算。原代码标准化后未统一按 cycle mask 清零，且 NaN×0 不会消除 NaN；真实缓存是否出现相关缺失情况没有重新检查。因此缺失健壮性也未验收。

**没有生成“可执行锁”。** [PREFLIGHT_STATUS.json](PREFLIGHT_STATUS.json) 是阻止执行的状态凭据；[LEGACY_CONTRACT_REFERENCE.json](LEGACY_CONTRACT_REFERENCE.json) 仅脱敏摘录固定旧锁中的数据/scaler/split 哈希与数量，不是重新拟合统计、真实数据重新校验或因果安全证明。调试额度没有消耗。完整原实现定位和 SHA 见 [ORIGINAL_IMPLEMENTATION_AUDIT.md](ORIGINAL_IMPLEMENTATION_AUDIT.md) 及对应 JSON。

## 4. 四项比较目前能否回答

| 预先指定比较 | 要回答的问题 | 本轮收益 / 反例 / 证据强弱 |
|---|---|---|
| R1 对 R0 | 编码器参数化替换效应 | 未训练，数值与反例均不可得；没有新统计证据，不能称纯容量效应 |
| R3 对 R1 | 真实差分在同结构内的增量 | 未训练，不可判断；不能把历史 A1/A2 差直接代入 |
| R3 对 R2 | 自相对表示相对绝对表示 | 未训练，不可判断；即使将来比较也需保留尺度/优化条件解释 |
| R2 对 R1 | 绝对 RAW 数值信息增量 | 未训练，不可判断 |

历史 seed2024 的 A1=2.939426%、A2=2.717899% 仍只作为既有缓存与历史实现下的描述。该数值差混有编码器变化；此前记录的 Stanford 收益集中和部分固定距离恶化也没有被本轮排除。没有新的 MAE、RMSE、τ50/100/200/400、逐电池改善率或置信区间，不能填零代替未测。τ 仍仅指记录偏移。

已排除的是“历史 A1/A2 只改差分输入”的解释，以及“末端 suffix 不变足以证明上游前缀因果”的推理。静态代码未发现 EOL/域身份等直接部署输入路径。尚未排除编码器参数化、绝对 RAW、差分表示、尺度/优化、域集中和原始 SOH 生成流程等解释。

## 5. 可写与不可写的结论

可以写：原训练与参考计算合同已核对；历史 A1/A2 存在编码器混杂；当前上游修复存在合成可达的未来依赖，并可传到共同 physical/scaler/anchor；原冻结 L 的历史逐点来源仍未闭合；依用户停止条件，32 个正式训练全部未启动。

不能写：本轮完成四臂匹配归因；真实冻结缓存已被证明全部或按某比例泄漏；差分有或无独立增量；自相对表示优于绝对 RAW；新的电化学因果机制、独立泛化证据或论文级创新已验证。

本次审计的优势是阻止在共同输入资格未成立时对小幅架构收益作机制归因，并保留 L 合同及所有历史结果。局限是合成反例不能量化真实发生率，也无法替代指定的32次匹配实验。

**当前不具备进入针对性高级网络设计的证据。** 需要先解释原冻结 L 中每个前缀 SOH 是否仅依赖当时已观察信息，并绑定实际历史脚本、输入文件和逐点来源。这属于数据资格问题，不能靠更复杂的 adapter 或幅度门控解决。本轮不修复数据、不启动 HCLD、outer、额外种子或下一轮矩阵；到此停止。

## 6. 复现与保存边界

只需 NumPy、CPU Torch、Git 及 SHA 匹配的外部上游脚本，不需要原始数据、缓存或 GPU：

```powershell
python scripts/audit_n36_mechanism_preflight.py --upstream-source <local-preprocess_Tongji.py>
python -m unittest discover -s tests -p test_n36_mechanism_preflight_guard.py -v
```

第一条命令成功表示审计复现完成，**训练资格仍为 False**。第二条包含合成检验；缺少外部脚本时会明确跳过该项，不能将这种跳过称为完整验证。本机三项均通过。源文件 hash 不符会先拒绝执行；审计 guard 对缺失、False 或人为 True 的凭据均拒绝放行。该 guard 仅属于本审计入口，没有改写或全局禁用历史 runner。

本地保存审计脚本、测试、合成传播数值、代码 SHA、旧锁脱敏引用、32个未启动单元和独立复核。因训练未启动，没有本轮 checkpoint、训练历史、逐电池预测/标签/mask 或恢复复算结果，不能假称已保存。远端增量仅限这些代码与脱敏审计材料，不包含真实数据、标签、权重、凭证或私人绝对路径；旧研究分支未修改，不强制推送。
