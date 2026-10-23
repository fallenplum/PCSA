# H/辅助路由：独立聚合复算器静态评审

2026-10-23。**所读快照的聚合数学、固定门槛及先验完成屏障顺序未见阻断。** 本报告只核源码；未运行测试、真实风险复算、模型、优化器、网络或 Git，未读取真实 records、数组、标签、预测或权重，未改科学锁及其绑定文件。

## 实际读取身份

| 文件（仓库相对路径） | 所读快照 SHA256 |
|---|---|
| `scripts/autonomous_research_20261020/verify_h_aux_route_aggregation.py` | `b38bf2e6460c4b750b94796240f36cf135e5967543614cc7de1de3f7541ec92b` |
| `tests/test_h_aux_route_aggregation_recompute.py` | `4f25c05aff2f98148474580684a0da998fd0febc4e23928fccb60a4dc57c2230` |

完整静态阅读最初 verifier 快照 `bae9a2b6500ea479153fb297d99449480f36edc1c4b54ec88ec4138e9d6107e3` 与最初测试快照 `42141b8748766685f8f574d5d4cd9ceb428be6a712545b62baa8ff00b1899675`，并对照冻结 `h_aux_route_analysis.py`、其复用的 `reference_transfer_analysis.py` 聚合定义，以及 `finalize_h_aux_route_audit.py` 写出的 DONE/结果/records 字段。随后静态复核上表最终快照的额外锁读取清单、公共计数说明及第 10 个元数据清单测试修订；该修订不改变聚合数学或读取顺序。最终人工测试文件含 10 个参数化实例。根报告首 8 个合成数值实例、第 9 个缺新 DONE 门禁实例及第 10 个元数据实例分批实际通过；**本审阅者没有重跑这些测试，也不把分批执行写成最终十项整体重跑**。

## 已核一致性

- **独立实现范围。** 实际 verifier 仅导入标准库，不导入生产 `analyze`、`_Audit`、scorer、模型或数组库。测试为取得合成期望值而导入原分析器，不等于生产 verifier 依赖它。复算误差源仍是已经保存的逐电池风险，不能称独立重建原始标签或逐点误差。
- **权重与种子。** 将各有支持电池的权重显式写为 `1/(有支持任务数×本任务有支持折数×本折有支持电池数)`，再以 `math.fsum` 聚合并平均两 seed 的风险。与生产的电池→折→任务→seed 顺序在代数上等价，容差固定为 absolute/relative `1e-12`。RMSE 是同层级的逐电池 RMSE 均值，不是宏 MSE 开根。改善比例先对同折同电池的两个 seed 风险求均值，再取严格改善指示；平局不算改善。
- **支持和 Ridge。** 要求完整 32 折、四任务、每任务八个不同留出域、合计十个域，以及恰好 928 条 group/fold/seed 记录。每电池保留十个窗口及零支持项；所有臂/seed的同电池窗口支持计数必须相同。Ridge 只接受一份 `seed=None`，不将其复制为两份种子风险。空窗返回 `None` 并保留支持计数；full/near 缺少折支持会使门槛失败。这里核的是支持计数和配对身份，逐点 mask 相同仍由冻结 finalizer 负责。
- **共同 epoch 对比。** `d_J=Risk(J_MR__C_BASE)-Risk(H_STRONG)`，`s_J=Risk(J_MR__C_FUSED)-Risk(J_MR__C_BASE)`，total 为融合对旧强基线之差；逐项核 `d+s-total`。三者均用同一共同 `t_H` 视图，属于标量风险的代数恒等式，不是物理因果分解。I_H/I_MR 的共同 base 逐电池风险另须与匹配 H_STRONG 完全相同。
- **双对照与双种子门槛。** I_MR/J_MR 分别只用自身源选择的 `S_FUSED`。同一候选必须同时相对 H_STRONG 和 I_H：两个 seed 各自全程 MAE 改善至少 2%、近端 MAE 恶化不超过 2%、全程 RMSE 不恶化；十域中至少七域的种子均值方向同时有利于两项对照；两项配对电池改善比例均至少 0.55；full/near 所有候选及对照折/seed支持完整。没有跨候选、跨 seed 或跨 checkpoint 拼接通过条件。
- **解码前屏障。** 固定 CLI 仅允许 `verify`，无真实路径覆盖参数。先要求本阶段 `FINALIZATION_DONE` 为 COMPLETE，然后核额外 verifier 锁的代码/test身份及发布凭证、科学锁身份、DONE 绑定的全部十个输出 SHA、新 192/64 未评分来源屏障及其发布凭证、records 不透明 SHA、RESULTS/GATE/DONE 对应关系；之后才独占写 CLAIM 并解码 records。输出排他创建，风险解码失败保留 FAILURE，不自动重试；完成前再次核输入 SHA。

## 需保留的边界

1. 最初快照的额外锁读取清单不完整；最终快照已补 verifier 锁、额外锁发布凭证、十项 DONE 输出的不透明哈希、两份代码身份，以及自身输出存在性检查和写后私有 scope 哈希。新增项均为固定相对别名，没有新增真实风险或数组读取。额外锁仍须绑定实际定版文件/test SHA，再由根发布和核远端，之后才可真实复算；本次没有真实生成或发布该锁。
2. 新 verifier 不复核全部训练账本、192 个工件或原始 held 队列；它依赖冻结 finalizer 与已绑定 DONE 的先前责任。它核聚合所用 records 的内部队列/支持配对，不独立证明标签生成、源划分或模型恢复正确。
3. 最终公共回执已明确拆分 `new_route_prediction_views=768`、`rescored_old_H_STRONG_prediction_views=64`，并声明 `new_scored_prediction_views=832` 指本阶段评分动作，不是新模型或 fit；另有 96 个旧 H/Ridge 背景记录。复算本身新增 fit/forward/optimizer 均为 0。
4. 未核真实远端发布状态、实际输出字节、运行时 I/O及未来真实数值比较结果。本报告不宣称本轮已经完成或通过科学晋级门槛，不修改旧 STOP。

置信度：**高，限已读源码的数学和屏障控制流。** 优势是用不同权重表达独立核聚合且门槛不放宽；风险是它共享已保存的风险来源，无法发现该来源在逐点计算之前的共同错误。
