# 最终执行成本与source配对统计

`audit.py`为只读JSON审计器。代码仅使用Python标准库。输入为执行锁、fit、history、step、recovery、工程验收及阶段回执，输出公开聚合JSON和私有逐unit JSON/CSV。

## 运行

```text
python audit.py --project PROJECT_ROOT --v1-private V1_PRIVATE_ROOT --time-private TIME_V2_PRIVATE_ROOT --public-output PUBLIC_COST_DIR --private-output PRIVATE_COST_DIR --time-interruption TIME_V1_INTERRUPTION_RECEIPT.json --time-archive-proof COMPLETE_ARCHIVE_RECEIPT.json --original-samba-failure-proof SAMBA_ORIGINAL_FP32_FAILURE.json --guarded-samba-failure-proof SAMBA_INFERENCE_COMPAT_REJECTED_BY_ACCEPTANCE.json --archive-root E_SOURCE_ADAPTATION_ROOT --time-archive-root E_INTERRUPTED_TIME_ROOT
```

`--historical-project`可指定旧baseline修复阶段的元数据树，默认与project相同。四个额外proof参数可以缺省，相关字段会显示缺失。脚本持续保留当前未完成状态，适合在训练阶段和最终评分阶段重复运行。

## 成本覆盖

| 项目 | 主要来源 | 汇总方式与缺失边界 |
|---|---|---|
| 正式120单元 | 90个V1的三个模型及30个TimeV2的执行锁 | 对每个unit保留当前状态，V1原Time30被排除 |
| 完成训练更新 | fit.successful_updates及physical_work | logical、已知physical、discarded、recomputed与uncertain分别累加 |
| 尚未完成更新 | steps/update JSON与RECOVERY_ACCOUNTING | COMPLETE明确计数，PENDING单列，缺少私有目录时保留未知 |
| 选中更新及停止 | fit.selected_update、stop_reason及history | 完成单元给选择分布，partial history仅作当前候选记录 |
| 5次弃用source调试 | V1四arm验收及TimeV2 SOURCE_PROBE | 每臂计一次，TimeV2的acceptance副本继续对应同一probe |
| TimeV1四次中断 | 最终E archive proof优先 | 取post-stop最终COMPLETE/pending，原现场回执另保留身份；缺最终proof时不猜最终数量 |
| source/target评价 | 对应阶段JSON回执 | 只累计完成数量与其已登记seconds字段 |
| Samba原失败 | 原FP32 proof及guarded rejection proof | 原目标调用失败、guarded工程尝试和被替代tracer分别列出 |
| 新Samba FP64 | source/target receipts及公开failures | 统计当前统一规则下的完成数、登记时间与数值失败标记 |
| Samba source精度差异 | source_FP32_difference回执字段 | 逐模型统计native point-MAPE变化的最小、最大与均值，及query、anchor、dense预测的最大绝对差；仅source比较 |
| 训练异常 | unit incidents与scheduler incidents | 两套回执可能属于同一次调用，分别计数，保留未确认optimizer步骤 |
| E盘归档覆盖 | ARCHIVE_STATE、逐unit manifest与文件stat | 核对两份完整checkpoint、选中source验证归档及source/target预测归档的登记SHA、当前size与fsync/retire证明 |

## 时间定义

`training_seconds`从compute_gradients调用前计时，到梯度裁剪后GPU同步结束。它包含该路径的输入搬运、前反向、裁剪及等待，optimizer.step、完整checkpoint写盘、初始化与数据加载另有时间消耗。

`validation_seconds`包含source评分及紧凑验证数组写盘，随后完整checkpoint写盘的时间未计入该字段。

`seconds_this_invocation`在数据、模型、optimizer与恢复设置完成后开始，记录最后一次成功训练循环调用的经过时间。它与前两项有重叠，应分别列示。

并行job的计时求和反映各job登记的经过时间总和。完整实验墙时、已回滚区间的计算耗时、失败前未写intent的forward/backward耗时，以及四次中断TimeV1的精确训练时间无法从现有JSON恢复，输出保留未知。完整optimizer checkpoint中的计时状态不会由本审计器打开。

Samba阶段seconds覆盖整次复算worker，包括数据与模型加载、精度转换、预测、独立评分、比对和归档。纯推理延迟采用独立统一benchmark的测量结果。

## 归档覆盖

`--archive-root`指向本轮source_adaptation归档根，`--time-archive-root`指向四次中断的独立interrupted_time_v1归档根。缺省时相应检查显示缺失。两处仅打开JSON证明和manifest，并对权重或NPZ调用文件stat。

完整checkpoint的SHA取自已完成归档时的SHA核验与fsync证明，同时核对当前文件size。归档driver会将原tar中的紧凑JSON manifest另存为缩进版，本审计保留当前JSON文件SHA，并严格按原打包器的排序紧凑序列化加换行方式重建manifest字节，与归档回执SHA对照。完整权重与科学数组的内容未经本次重哈希，输出对此单独标记。尚未归档、评价尚未完成、快照缺少后续fit回执、文件缺失或size不符均保留partial状态。

若元数据快照比E归档更早，归档中新增单元会显示project-fit身份尚未匹配。这类差异应以最终完整元数据重跑确认。脚本不会改归档driver状态、删除文件或修改旧回执。

## source结果配对

只为已完成fit配对历史source-selected结果。同unit、fold和seed必须一致，新fit的original_fit_receipt_sha256与旧完整fit或认证复用条目匹配，并核对source评分电池数、点数及逐来源支持。

主配对为原native point-weighted MAPE，另保留source-domain-equal MAPE。公开表提供逐arm与arm/seed的完成配对数、旧新均值、差值与方向；私有CSV逐fold/seed保留全部单元。未完成单元显示缺失，当前完成子集的均值仅作快照。脚本没有调整预算、取消训练或读取target标签的执行入口。

## 安全与复验

Reader在读取前检查JSON后缀。模块不导入torch、不反序列化tensor、不打开NPZ数据。公开聚合不包含机器地址、私有路径或电池ID，完整输入路径及SHA清单仅写私有明细。

`test_audit.py`的11项合成检查覆盖90加30注册、physical与logical差异、partial/pending、五次debug去重、446次中断工作、Samba失败类别、source支持差异拒绝、归档登记与当前size分离、路径约束及非JSON访问拒绝。验收为零真实数组、零模型forward、零optimizer和零SSH。
