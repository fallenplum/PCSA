# F0集中/联邦共享训练路径只读审查

日期为2026-11-13。审查对象为新F0 `scripts/common.py` 与 `scripts/train.py`，以及调用的历史原BOTH损失、SR-111前向和参数定义。代码仍在父代理准备阶段，本文件只对下面认证的字节版本负责。

| 文件 | SHA256 |
|---|---|
| scripts/common.py | ad96be6b9e623c58b78f54a4fbc390801402aae3b1199e9cc18bdea2655196f2 |
| scripts/train.py | 166e8f55e7ad2c778dca23abc3cd622cadadbbd0174878a8b7a935c4222367e2 |
| private/test_optimizer_review.py | 7585f689589d3bb41209763ab932f912899fdaf09f739f09490b0db06fee8185 |

**本次审查没有发现使已登记数学目标或标签边界直接失效的实现硬错误。6项合成QA全部通过，其中使用了实际SR-111构造器及真实前向/反向。未加载任何私有checkpoint，真实数据读取数、目标标签读取数与正式优化器更新数均为零。**

## 1. 已核对的共享数学路径

### BOTH与合法分母

`objective_gradient`先根据完整客户端batch确定原128个query的合法监督数、K100 anchor支持和辅助cutoff anchor支持，再将microbatch误差和分别除以这些完整分母累积。它调用历史`batch_losses`，在减法前用`torch.where`清理无效标签与预测。辅助前向没有替换future query坐标，与当前SR-111默认`query_records`一致，只有输入cutoff和辅助anchor监督改变。

合成QA使用实际100525参数模型，两块生成电池、部分缺失query与NaN无效anchor。microbatch1与microbatch2得到相同支持与合法有限梯度，并在登记测试容差内一致。其验证了当前函数的batch分解逻辑，正式GPU完整32/8还需要父代理的有限GPU验收。

### CENTRAL

同一步中的九客户端梯度都在同一参数点计算。每次`objective_gradient`清空模型临时梯度，但此前梯度已经独立clone并按固定客户端权重累积，随后才执行一个global SGD更新。该实现确实对应客户端完整batch归一目标，不能和历史mixed-pooled目标直接等同。

### FedAvg、FedProx与SCAFFOLD

各客户端从当前轮相同global权重开始。FedProx使用本轮固定global参数，增加`mu*(w-global)`，没有参数数归一或microbatch重复增加。

SCAFFOLD在本轮所有客户端更新完毕前保持global control固定。每客户端从端点位移计算Option II并保存新client control，最后按同一电池数权重重算global control。因此不会在后续客户端中混入本轮已经更新的global control。客户端control跨轮保存。

合成解析测试验证20步Option II等于平均原始梯度、非均匀权重control恒等式，以及E1的FedAvg加权端点与集中加权梯度更新一致。

### 辅助cutoff与随机流

batch索引与dropout种子由fold、client、round、local step分别确定，训练策略名称不进入key。CENTRAL与FL使用相同batch/辅助cutoff/dropout索引流。辅助cutoff索引为`(round*20+step)%3`，440步分布为147/147/146，没有每轮重置。

相同随机流有助于比较训练策略，参数轨迹不同仍会产生不同梯度。微batch形状保持一致时可以复用dropout随机序列，不能据此声称不同算法更新完全相同。

## 2. LOCAL与source选模

LOCAL每客户端保持独立模型，并在共同轮时点用固定`n_k/N`求预测平均。整个ensemble只使用一个source全局point-weighted MAPE选模。保存的selected包含同一共同轮的九模型及其权重，没有逐客户端择优或验证域身份路由。

所有正式策略每完成180梯度当量进行一次验证，22轮对应22次候选检查。update0未加入候选。并列以`1e-12`容差选择更早者。统一source评分使用原dense插值、原native评分函数及同一合法mask。

## 3. 恢复状态与访问边界

当前`last.pt`保存global、active客户端、完成客户端端点、加权累积delta、全部client/global control、round/client/step及计数。每成功本地步保存active状态，每完成客户端同时保存端点聚合与推进后的client游标。重启时根据这些游标恢复，当前代码没有明显的已完成客户端重复聚合路径。

采样和dropout按显式索引重新生成，因此恢复不依赖进程已经消耗的随机数总量。对该恢复协议的逐位一致性尚需父代理的真实引擎中断QA，本子任务没有运行正式训练或模拟进程崩溃。

`common.inputs`仅传入raw、reference、point_mask。未来标签、capacity_state与评分mask只用于loss或评分。train/validation路径拒绝本fold目标域成员。target角色读取要求先有全部15个正式source选择封存，并核对receipt SHA。原模型前向根据cutoff构造允许mask，未来query是固定已知坐标。

当前真实SR-111构造器的BatchNorm计数为零。现有buffers为位置/查询等固定张量，因此只聚合可训练参数没有遗漏需要联邦同步的BN运行统计。若后续引入可变buffer，必须重新审查这个结论。

## 4. 仍需由执行器完成的验收与披露

- 本审查没有验证新执行锁内数据/代码清单是否完整，没有读取真实缓存或服务器工件。部署后仍需核对全部数据、scaler、初始化和代码SHA。
- 真实GPU前向、完整32/8分母、prefix隔离及中断恢复由执行器的有限验收覆盖。当前CPU合成QA不能替代它们。
- 异常失败时的损耗与重试次数由controller独立记录。`last.pt`中的成功更新计数仅代表已提交状态，崩溃后重算的物理成本应另计。
- 已完成receipt的快捷返回当前重点核对selected SHA。归档/评分工件的独立复算与SHA验证应在统一封存、评分和最终交付中补齐。
- pilot目前沿用`fit`内部两次验证中的source-selected最佳点。如果协议最终采用pilot末点，controller需要明确改用末点指标。两种做法都须在读取目标结果前冻结，避免文档与实际选择口径不一致。
- 无裁剪SGD具有有限数值失败风险。失败应按登记策略记录，不能悄悄裁剪或改为AdamW后继续沿用同一科学身份。

## 5. 证据边界

优势是共享监督、算子和状态更新的路径能够被直接检查，且SCAFFOLD关键恒等式具备数值QA。局限是本次只读审查和合成反向没有给出任何联邦迁移性能证据，也没有检验真实网络、隐私保护或未知目标来源泛化。

结论置信度为高，仅针对已审查字节版本的目标与算子一致性。真实执行稳定性和研究收益的判断需要完成登记F0及统一评分。
