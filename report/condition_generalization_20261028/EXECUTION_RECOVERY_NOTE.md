# 同身份文件写入恢复

首个正式单元 R/N/42 在第 368 次 optimizer 更新后，checkpoint 临时文件已完成序列化、flush 与 fsync，但 Windows 的读取占用使最终原子替换失败。为修复并恢复该单元，暂停了当时的执行进程。原故障、运行日志及第 367 步 checkpoint 均保留在本地。

停止全部本轮写入者后，完整核验临时文件：执行锁与单元身份、模型/优化器/AMP/RNG 哈希、批次实际排列与 offset、验证事件、更新计数及 journal 中 token 368 均一致。该临时文件包含有效的第 368 步 post-step 状态，已原子提升并将对应 PENDING 记账确认为 SUCCESS。恢复没有重放 optimizer，新增或作废更新均为 0。另一在途单元沿其既有断点继续。

原执行锁、31 份冻结源码、数据、scaler、划分、模型、损失、选模规则及预算未改变。额外工程 helper 只在本进程替换 checkpoint 写函数：序列化一次，最多 8 次原子替换，间隔 250 ms；不重做 forward/backward/optimizer，不消费模型随机数。4 项合成文件恢复测试通过。

公开绑定记录为 ENGINEERING_REPAIR_MANIFEST_V2.json 与 ENGINEERING_RECOVERY.json。V1 是摘要输出接口修复前的登记，不是本轮实际恢复入口；其历史记录保留。实际恢复入口为：

```text
python -m scripts.condition_generalization.checkpoint_recovery run --manifest results/condition_generalization_20261028/ENGINEERING_REPAIR_MANIFEST_V2.json
```

此后只读日志和完成回执查看进度，不再读取活跃 checkpoint。Git 传输异常单独记录并继续科学执行，不触发重训。上述工程恢复不构成额外配置或新的科学实验，最终训练更新与 AMP 跳步以完整台账和独立 journal 为准。
