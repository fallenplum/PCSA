# 已资格source任务库存：可复用合同与曝光边界

2026-10-21。仅读既有协议、manifest/锁、回执、聚合报告和私有文件存在信息；未解码原始记录、NPZ/Arrow数组或逐电池未来标签，未访问sealed/outer，未联网、拟合、预测、创建划分或Git写入。以下是数据载体可复用性，不是新科学问题或网络晋级授权。

| 已通过的source产品 | 当前确有的信息、目标与支持 | 能执行的任务与不能越过的边界 |
|---|---|---|
| **C-v1：原4任务source train/val** | 冻结100条提供容量历史`S`及本电池`z100`、原mask/scaler与128固定记录query；已完成32神经fit、20 Ridge fit、8函数单元。目标为max discharge-Ah/(prefix静态nominal×DoD)的记录容量代理，**没有认证的标准RPT状态**；本基线缓存只取容量信息，不因此认证RAW/C联合信息。 | 已经是**不给未来操作的边际容量预测**，可复用强history-only下限；source-validation及随后inner已暴露，不是新source OOF或未见域。不能把记录偏移称物理时间/循环，也不能将旧L的RAW或标签合同直接搬来当C匹配实验。依据：[原合同](BASELINE_PROTOCOL.md)及`results/.../baselines/SOURCE_INPUT_MANIFEST.json`、`SOURCE_COMPLETION.json`。 |
| **Kim：全部72 aging / 24 recipe组** | `KIM_RECORD_ORDER_PRODUCTS_V2`真实产品PASS；5项过去容量×72=360、10项DI×72=720、20个未来容量槽×72=1,440；当前已保存72份input NPZ和72份独立target NPZ，manifest在训练锁中绑定。过去/未来L/M/F/H类别计划来自元数据；固定k4和记录事件边界已审。未把整段I/V/T原始运行数组作为现有输入产品保存或资格认证。 | **HF已实际测试仅历史、HP已测试历史＋过去类别**，两者不使用未来计划；HC/HO是另外的信息预算。因而未知未来的信息控制已有可执行参照，但不是新的未曝光任务。物理时序未认证：23例/7,873次clock回退，仍保留记录顺序合同。72例/24组及原三fold均已开发；额外8例dynamic虽完整归档、数值未读，**尚无本轮已资格产品**，不能直接启用或称已验证held-out。依据：[信息合同](kim_information_controls_v1/PROTOCOL.md)、[记录V2](kim_operation_source_v1/SOURCE_COORDINATE_CONTRACT_V2.md)及`results/.../kim_operation_source_v1/FULL_RECORD_ORDER_V2_RECEIPT.json`。 |
| **Farasis：discharge_cap字段的32 source / 18组** | 后继产品资格PASS，原659行=658容量观测＋1有原格证据的结构非观测；32例均可构造、有至少1条历史和2个不同未来测量时刻。文件层面32份INPUT、TARGETS、审计前缀Arrow及rpt缺失RAW Arrow全部存在；既有补充核验29例有本轮RAW支持、3例无。**每例当前只有1条已可得RPT容量历史**，另有前缀I/T/V等字段、mask、覆盖/暴露和测量/可得陈旧间隔。 | 三者中最直接提供**“旧RPT＋观测缺口内工况→未知未来日历提供容量”**的现成载体：c=r+7天，未来操作不进入预测，未来RPT时间只供监督/评分，固定0..365天接口。该问题已做192fit的H/IT/ITV比较并STOP复杂化，不能伪装成从未研究；可复用缓存审查实质不同的新问题，不重启旧V主张。RPT值只是离线假定离开episode后可得的提供产品，不认证统一C/3、在线发布时间或Q(c)。32/18及原4fold已开发；其余54 source只有schema等不同程度资格，全部sealed37例继续隔离，均不计立即可用的未曝光新任务。依据：[前缀合同](farasis_contract/PROVIDED_CAPACITY_PREFIX_PROTOCOL.md)、[后继信息合同](farasis_contract/observation_product_v2/INFORMATION_PROTOCOL.md)、[RAW支持补充](farasis_contract/observation_product_v2/V_RAW_SUPPORT_READ_ONLY_SUPPLEMENT.md)、`QUALIFICATION.json`及`SUPPORT_GATE.json`。 |

**没有发现“已通过数据资格、已冻结且尚未暴露”的新source-only评估划分。** 现成数据足以继续做诚实的source开发研究；同数据新问题或新split不能恢复盲态。未知未来操作不阻止边际预测；缺少截止处独立标准容量也不阻止预测提供容量，但会限制把收益拆成“恢复当前健康”与“预测未来老化”。source-context若重新立项，应与已存在的共享history学习器、拟合样本预算及计划预算区分，当前库存本身不证明新context方法必要。

## 当前核到的身份

均为本地原始字节SHA；本次没有重新哈希全部私有数组，也不认证跨Git换行后的字节相同。

- C-v1 `SOURCE_INPUT_MANIFEST.json`：`0b77f8eb97643f453034be10122e0cf0c89c411e8aed8c268fc74024eb28f106`；`SOURCE_COMPLETION.json`：`601f579b65ecadab56975ce529dac887fa88b436e566701796dde1f97114a705`。后者是原source阶段收据，inner后来已执行，不能用其当时`inner_evaluations=0`覆盖后续开发暴露。
- Kim全72产品回执：`3b15e2041a85496ae8074bd2110f13f05a7dc540d0b02627465b47250b3a4974`；私有`CASES.json`当前SHA及训练锁绑定均为`debb0c1e1f17fe6b52df14807834c4eef8769535e9d0fa883508162c18287ec7`。只读manifest和文件存在，未读取72份输入/目标数值。
- Farasis后继`QUALIFICATION.json`：`c04971cc0d54318bfe575e31e9be65da3414a0c12bb6a036b52a328322a804d7`；现有`SUPPORT_GATE.json`：`65d3cf6fa6dbf489b4d8dc520cae9cc136ae04ef4f2d87354d1e54ba2a1c6c36`；前缀完成回执：`0e567419b7b784ec6afa97e8a86a29519dcd5174536ff13a25919413607f3f3e`。原产品STOP/首版工程失败及后继事后修订身份仍保留；资格PASS不能追溯覆盖旧STOP。

**EIS不在可执行清单：V1 STOP及V2单次失败均保留；原108拟合完成0、失败0、未启动108，不得误启。** 旧N46/PRFA、DI/顺序和V等主张的STOP同样不是靠本清单解除。

优势是已有强基线、独立输入/标签产品和真实执行回执，可避免重新做全面清洗。风险是全部现成source均已开发、标签语义与实际工况混杂、小组数及坐标限制；不能靠换更高级模型消除。对现有回执、文件库存及输入合同的判断置信度高；对新问题的机制价值和外部泛化，本清单未作验证。
