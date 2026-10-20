# V2资格接口与人工验收范围

当前仅实现及纯人工验收：25/25测试通过，真实资格prepare/run为0，真实TARGETS/原始/Arrow读取为0，fit/scaler为0，无Git操作。前两轮开发测试的临时目录及人工fixture错误已在ACCEPTANCE登记；它们不是数据资格失败或模型结果。人工测试不构成真实三格空值证据，不预填真实QUALIFICATION或执行锁。

## 接口

- 入口：`scripts/qualify_farasis_capacity_observations.py --prepare`及`--run`，准备和一次执行严格分开。
- 公开命名空间：`report/autonomous_research_20261020/farasis_contract/observation_product_v2/`；资格证书`QUALIFICATION.json`，资格锁`EXECUTION_LOCK.json`。私有命名空间与此同名，位于既有farasis_contract缓存下。
- `verify_public_certificate_binding(prefix_public=builder.PUBLIC)`只读公开JSON及SHA。成功返回`certificate_sha256/source_lock_sha/source_completion_sha/status/namespace/old_STOP_certificate_sha/adjudication_result_sha256`。它不打开私有INPUT/TARGETS、原始文件或Arrow，不自动运行prepare/run。
- 新证书用`identity`保存新脚本/协议/测试/验收身份；不为旧runner伪装为旧证书。下游如另立项，必须显式适配新接口。

## 强制绑定与保留

锁/证书包含旧source公开和私有锁SHA、completion、32份TARGETS/DONE/公开receipt/artifact映射，以及旧资格STOP证书和旧资格公私锁SHA。prepare实际核旧资格私有锁及其snapshot。旧STOP字节不得重写。

首版技术FAILED的公开失败文件及私有FAILURE/CLAIM/LOCK哈希独立保存。新资格只接受`structural_empty_adjudication_v2`实际EMPTY结果、对应DONE、RAW_CELL_EVIDENCE不透明SHA及READ_LEDGER一致性；不解码原格证据值。技术v2工作簿/字段/行/index/TARGETS身份须与原冻结source相同。

技术v2的`header_columns`按identifier/timestamp/capacity三个语义键定位；目标地址必须等于对应列字母加原行号，三列唯一。不从有序header名推断A/B/C，也不把“至多64个header格”误作“列号至多64”。核读账本须满足header元数据数量3–64、目标3格、未收集其他行值、无目标数值/日期转换、技术尝试累计2次及既定XML字节上限。

仅同一被证明原始空行且缓存严格空/false一致才分类为`STRUCTURAL_EMPTY_CAPACITY_NON_OBSERVATION`；该规则不依赖F07编号。全部32例、全部原行、全部原mask不改变。证书逐例列原行数、容量观测数、结构空非观测数和冲突数。部分损坏容量、无原始证据的空行、重复ID或不完整表使整个V2 STOP。没有容量高低阈值。

真实执行排他CLAIM，失败保留私有stage/error_class/error_message；不自动重试。公开stdout仅状态及异常类别。公开下游校验只读公开身份链，无需把任何heldout标签交给预测角色。

## 科学和预算限制

这是事后产品语义修订，必须连同旧STOP及技术FAILED报告，不能称旧实验原先通过。它不认证标准C/3、在线发布时间、Q(c)可观测或模型新颖性。原全类型标准C/3 NO_GO不变。

本阶段不生成训练矩阵或fit锁、不授权模型执行。旧192拟合计划永不启动；任何后继合同的累计真实fit尝试仍最多192。当前单历史容量、HOLD=OLS、无RAW和测量可得时钟限制不改变。优势是对结构非观测给出直接原始字段证据并保留失败；风险是事后规则来源和仅三字段的有限认证。实现可靠性的人工证据较强，真实产品资格目前仍待实际技术证据和独立执行，不能把两个层次合并。
