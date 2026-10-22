# Reference transfer 工程中断与恢复边界

2026-10-23。本轮当前是**工程中断、尚未完成**，不是模型数值失败或科学效果结论。原执行锁、runner/common、source 回执及 RUN_STATUS 均未修改；没有启动恢复训练。

## 已核实的中断证据

- 原统一执行会话57398的 exit1 由 root 的执行结果提供，未在本审计重跑。独立审计实际再次用 Get-Process 查询已登记父/子 PID 49340/30004，均不存在；复制归档后再次核查仍不存在。该证明限定于本矩阵登记的进程。
- 按原288单元清单实际枚举并调用原 `runner.checked_receipt`，**22单元 COMPLETE、30次拟合完成：20神经拟合及2个Ridge网格的10次拟合；1个部分单元、265未启动**。所有完成回执登记的工件哈希通过。不能依据落后的 RUN_STATUS 将当前状态写成“失败0且全部正常”。
- `F003__HMR__seed42` 没有 source receipt/DONE/FAILURE。其日志明确记录：`progress(EPOCH_COMPLETE)` 中 `ledger.json.tmp` 原子替换 `ledger.json` 遇到 PermissionError/WinError5；异常处理的 `progress(FAILED)` 再次遇到同一错误，因此尚未走到 FAILURE 写入。具体操作系统占用来源未认证，不能归因为已证明的数值/模型失败。
- 22个完成单元共8105次优化更新；部分单元已319次，总计已发生8424次。本次审计新增优化更新、模型构造、forward及拟合均为0。

## checkpoint 与可恢复游标

`last.pt` SHA256：`5ac505f5af1749cdaeaea5883e030dc21a412c3da682c6815a8f83db974de07a`；`selected.pt`：`c753e29494ea17405b13ea2d8d9c5ae032ffd0b318007a0937df7da7acbb49e7`。

两份已授权 checkpoint 的只读反序列化证明：last 是完整 epoch29，history/orders各29且连续；attempt 为319次 optimizer step/update、0 empty batch、同一正式 fit attempt1但尚未完成。fit325条，29×ceil(325/32)=319。6组 AdamW 参数状态均有 step/exp_avg/exp_avg_sq，step均319；Python、NumPy、Torch及shuffle generator四类RNG齐备。unit、执行锁、初值、common head及模型state SHA均匹配。selected/best也为epoch29，state与last相同；没有公开source-validation风险值。

磁盘 `history.json` 仅28轮，但与checkpoint的前28轮完全一致；`orders.json` 29轮与checkpoint一致。恢复游标应取完整checkpoint，不能因较旧JSON重新执行第29轮。

新增游标验证仅将已保存shuffle状态克隆到临时generator，执行一次 `randperm(325)`：epoch30顺序SHA为 `25238000eae90ae45ea289e25cc7686afccd0ef00c6c1a91728a0c70f196ea15`，与同F003、seed42的已完成H/H_STRONG/HM三臂第30条完全一致；三臂前29轮order及训练query支持数也一致。原checkpoint状态及真实训练generator未修改；这是RNG游标验证，**不是重放优化**。

现有证据支持另行登记从epoch30延续同一fit，**无需重放已发生的319次更新**。但未实测恢复后与“从未中断”的反事实逐值一致，不能提前宣称该等价已获验证。

## 限制与后续工程门禁

前29轮的 `seen/nonzero` 梯度累积未保存在checkpoint，`gradient.json` 也未产生，完整前缀梯度覆盖计数无法精确重建。不能为补该诊断重训或重放优化，也不能将仅恢复后的覆盖数冒称整条训练轨迹；相应诊断口径必须在工程恢复锁中明确。

任何恢复必须先以新工程锁绑定本审计、完整快照、checkpoint/optimizer/RNG、原科学执行身份及恢复游标，推送并核SHA后由root执行。原unit的CLAIM禁重入和未完成事实保留，不直接重跑旧unit命令；不改变数据、信息臂、loss、选模规则、训练总预算或旧STOP，不重新选择样本/窗口。当前没有新增恢复执行、held评分或科学收益结论。

归档为私有不可覆盖目录 `engineering_recovery_v1/pre_interruption_snapshot`：原部分目录全部文件及日志共10份、4,751,295字节，仅按原字节复制，逐文件源前/源后/副本SHA一致，不删除、移动或替换原件。快照manifest SHA：`7e05e27f636e0c903f4c615826a2fee66fd43e2ef9cb699def68e64b8a6297c0`。完整checkpoint、source-validation预测/标签工件及含本机路径的日志只在私有快照中保留。

公共 `INTERRUPTION_AUDIT.json` SHA：`c4416c4dae7526b1b9d8837a351301a51d358869d3bcaf9d57dad4ae537b310e`；私有审计SHA：`eadd50b250a439d8ae555ff900569fa16b03c371ae0360260c9c6c9d6d7157ad`；审计源码SHA：`b595c9fd135a4f050e76f0502bc0d36715cb1ea676ad619cff696c93929cc6d4`。公共仅匿名单元/文件名、哈希、游标和计数，不含电池原ID、标签、权重或私人绝对路径。本次无held预测/标签数组解码；完成单元的既有held预测仅作回执要求的不透明字节哈希。

执行与checkpoint游标证据置信度高；操作系统具体占用原因、未中断反事实等价及科学机制结论均未证明。优势是避免重复优化并保留原失败身份；风险是梯度前缀诊断缺失及恢复过程仍需独立执行验收。
