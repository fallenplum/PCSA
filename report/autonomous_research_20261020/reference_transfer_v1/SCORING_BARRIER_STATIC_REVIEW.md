# 首次held评分前的发布屏障静态审查

2026-10-23。训练仍在运行时进行的独立只读审查。**未发现合规driver→finalizer路径的提前评分漏洞或API错配；当前不具备评分条件。** 本次检查时 `SOURCE_COMPLETION.json` 及其私有发布凭证尚不存在，不能将本报告当作288单元/416拟合的最终完成验收。

没有运行训练、测试、模型、评分或真实数组加载。只读源码、既有工程审计/续段计数元数据，并对冻结源码及原22回执作不透明SHA核验；未读取source-validation风险值、held数组、模型权重或标签值，未调用Git/网络或修改冻结代码。

## 必须按顺序满足的屏障

| 层次 | 代码与实际守卫 | 首评分前要求 |
|---|---|---|
| 每单元完成 | `run_reference_transfer.checked_receipt:32–55` 核COMPLETE、unit/原锁、全部登记私有工件及execution receipt SHA；MLP须1次、Ridge网格须5次attempt与completed | 288份回执全部通过；不能以RUN_STATUS、PID退出或仅有checkpoint替代 |
| 未评分预测封存 | `completion_barrier:464–478` 遍历原清单，固定416完成拟合，并登记每unit source receipt和held预测SHA | 没有缺单元、重新选择的预测或额外refit；训练末尾无活动worker后再发布 |
| 发布 | 原scheduler `run:543–546` 发布SOURCE_COMPLETION；`common.publish:340–366` 限本stage JSON/CSV，检查独立分支、stage allowlist、无额外staged文件，并push后比较本地/远端SHA | root须保留完成发布证据，随后写私有 `SOURCE_COMPLETION_PUBLICATION.json.sha256` 等于实际barrier原字节SHA |
| 全部工件复核 | `finalize_reference_transfer.verify_barrier:75–115` 核288/416/未评分、完整unit顺序、每回执/held预测SHA、实际attempt/completed总和，以及共同初值/head/shuffle/query支持 | 必须在held目标读取前执行；旧barrier存在时scheduler可能直接返回，finalizer的重新复核不能省略 |
| 工程续段绑定 | recovery driver的 `finalize_with_context` 先调用上述全屏障，再调用 `verify_continuation_done` | 核同一续段unit、原/工程锁、当前source receipt SHA、零重放/零新增fit及历史中断/续段各1 |
| 目标读取 | `common.load_held_labels_after_barrier:289–328` 再核精确完成status、原锁与发布SHA；按登记原source-train角色及目标trace路径/SHA白名单读取target/mask | 每折一次，9个预测共用同一对象，禁止在训练器或部分完成时调用 |

**发布凭证需要显式收尾。** 原scheduler执行push/remote核验，但不自动写 `SOURCE_COMPLETION_PUBLICATION.json`。这不是提前评分通道：缺凭证会拒绝评分。训练结束后root必须先核完成barrier实际已发布，再创建该私有凭证；本报告没有代写，也没有刷新远端。

**最终评分必须使用工程driver的 `finalize` 入口。** 冻结的旧finalizer仍有其独立CLI，但不附加工程历史。直接调用旧入口即使数值屏障通过，也不能完成本轮要求的工程交付。无需为此修改冻结旧文件；由root严格采用已登记driver入口。

## 同fit续段与原22单元复用

- 当前科学锁仍为 `7f096290660e5d8f567d38d842af1c9355cdb78333eb819bb2e35238c176dfda`，其11份源码当前SHA全部匹配；工程锁 `4eb8fd6dfdf16799013ea2e4a6d4ab57d4c213378ed6d56adf796feff41069d3` 绑定原锁，其7份工程源码SHA全部匹配。本地工程发布凭证SHA也匹配，未在本次重新联网核远端。
- 工程锁中22份 `completed_reuse` source receipt当前原字节SHA全部未变。后续scheduler对这些单元仅校验/重新发布，不调用fit；最终 `checked_receipt` 还会核它们所绑定的原权重、预测和其它工件SHA。这里的实际复核仅限22份回执字节，不冒称本次已再次遍验全部私有工件。
- `CONTINUATION_DONE` 的元数据为prefix319、total440、additional121，319+121=440，replayed0、new formal fits0、历史I/O中断1、工程续段1；其当前source receipt SHA匹配。没有读取其模型或source-validation评分。最终总更新数以原每单元attempt的累计值相加，不能再把prefix319或续段121重复相加一次。
- driver在生成新进程前仅替换scheduler子进程入口路径，未来未启动单元仍执行冻结原训练函数；已续段unit被独占入口/完成回执阻止再次拟合。原科学预算仍为288执行单元、256神经加160Ridge＝416拟合。

## 最终账本、梯度证据及分享边界

合规driver在原最终accounting增加 `historical_IO_interruptions=1`、`engineering_continuations=1`、`replayed_optimizer_updates=0` 及prefix梯度累计未保存的说明；报告首段替换原“失败/未启动/fit重试0”以区分最终未完成数与历史中断，并保留末尾工程说明。已静态核对该替换短语与原UTF-8字符串精确匹配且唯一，不存在因控制台显示编码造成的实际短语错配。

前29轮梯度覆盖累计仍不可复原；续段的coverage只能作为整条fit的下界。模型/优化器/RNG装载验证、一次下一轮shuffle验证、同源数值体和最终权重恢复是不同证据，均不替代未中断反事实的实测逐位比较。最终“fit重试0”仅指没有重训整个fit或重放更新，不意味着历史从无进程失败。

本轮root应将工程锁、INTERRUPTION_AUDIT、私有snapshot manifest身份、续段回执和I/O回执范围一并列入最终交付审计。`CONTINUATION_DONE`不是单独的288回执审计器；当前完整调用链由原 `verify_barrier` 先承担全矩阵验收，再核工程绑定。不得直接绕过这一调用顺序调用held标签helper。

公开的unit/域/任务/seed和源验证/held最终汇总属于已登记共享范围。静态检查中，原训练回执仅写聚合source-validation及私有文件不透明SHA；analysis返回总体/task/domain/seed比较和计数，不返回电池ID列表。逐电池rows、held目标、预测、权重、scaler、带私人路径的日志及完整I/O细节保存在private；common发布allowlist不接受NPZ/PT或private路径。最终实际文件仍须在产出后进行一次内容隐私核验，本次源码检查不能代替它。

## 本次结论及范围

无须更改已冻结科学/工程代码即可继续既定训练。首次评分前的实际阻断条件是：288/416未齐、任何工件/初始化/顺序不一致、barrier未发布或发布凭证不符、续段完成绑定失败；出现任一项即停，不生成或查看部分held评分来决定剩余训练。

静态守卫完整性的置信度高；全训练完成、远端最终barrier、正式评分及科学效果均尚未在本次审查验证。历史source/开发暴露、粗域和重复任务限制保留，不以此次工程审查宣称独立泛化或研究创新。

审查源码身份（当前原字节SHA256）：

| 文件 | SHA256 |
|---|---|
| run_reference_transfer.py | b9421ccedaa62c5085c244f8132c4ffaf91e3fdcef9f6e658d3bfe6c4a2c56cc |
| recover_reference_transfer_io.py | 10963bb76265f86cf2c3ecf53b60b7e119cb90b6c510583b5cdd56aea3eae119 |
| finalize_reference_transfer.py | 8e09d26f4570912f0d265e7976be3a261e0c7ec7fbb67d6e7e4b779439099478 |
| reference_transfer_common.py | 5bf05322a4005885c31e277e459471cfbb76f2ce76915d2ec2a8403645d9d137 |
