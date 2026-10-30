# 进度文件共享锁：工程中断与恢复规则

本附录在正式运行期间登记工程兼容处理，不修改原执行锁、科学代码、模型、输入、损失、优化器、随机数规则、预算或选模。它不是训练结果报告。

HUST/B0-FAIR 的第2660次成功更新已写COMMIT及step记录，随后 `on_step` 写 `RUN_STATUS.json` 时，Windows `os.replace` 因共享读锁抛出 PermissionError。原完整快照在2600，2601–2660共60份梯度INTENT与提交均保留；选中状态在2400。原异常和原始字节继续保留。CP按原调度继续训练。

本机请求FILE_SHARE_DELETE不能保证持有读句柄时原子替换成功。移除独立审计器对该热文件的普通读取，并停止用PowerShell热读它；不把这一措施说成保证不再出错。

兼容包装仅对 `RUN_STATUS.json` 的 PermissionError 用相同payload、相同目标路径作最多五次退避重试（0.02/0.05/0.1/0.25/0.5秒）；仍失败只丢弃可重建的遥测，保留私有异常及payload哈希。其他路径、其他异常、checkpoint和科学工件错误均继续抛出。12项纯合成分支检查通过，0模型前向、0优化器更新、0真实数据训练。

原运行完成其余任务并退出后，恢复器必须核实宿主PID已退出并取得同一排他锁，认证原中断确为该遥测错误、其余任务完成、尚无源选择封存或新目标评分，随后调用冻结的原 `train.fit` 读取原2600快照并物化原60份梯度，从2661开始新增逻辑更新。物化不是新样本、前向或第13条训练轨迹；物理optimizer调用和恢复耗时另记。仅在该单元COMPLETE后归档原failure至resolved_incidents，随后由冻结原driver正常封存全部12个source选择，再统一目标评分及独立复算。

公开代码副本 `TELEMETRY_IO_COMPATIBILITY.py` 与私有执行脚本字节相同，SHA256为 `9a081d3009092d077065966a3041c0e0fff8e9031fce802541d388c8a03af8eb`；原LOCK仍为 `db0530e2daac9999279ad2965447c9c9bf2d73d6a909fb362d3f7deb26938594`。恢复尚未在撰写本附录时执行；实际结果以之后的恢复收据及独立审核为准。最终“未解决失败0”不能写成“从未中断”。

已登记一个持久等待队列，SHA256为 `b96753bdbdd37f102e382f67773a131f590ce0dc5a57e1824b270deb9889ce08`。原进程存活时它只检查该进程的命令、工作目录和创建时间，不调用模型或优化器；退出且上述门槛通过后才调用同一已测试恢复器。遇到其他失败或身份变化则退出，不扩大授权矩阵。队列自身有排他锁，且不替代训练器的原排他锁；此安排确保本轮可以连续接续，不需要再次等待指令。

## 第二次运行中断与当前接续

原主进程在 ISU_ILCC/CP 的 `journal.commit` 打开梯度文件计算哈希时收到 `KeyboardInterrupt`，已记录退出。中断来源未知，不能称为模型数值失败，也不能推断是用户主动要求暂停。旧等待队列在宿主进程表中已不存在，其旧QUEUED文件是陈旧状态，退出原因同样未知；没有进入HUST补齐。

CP 原完整快照是成功更新1000、attempt1001、AMP跳过1；原selected为900。后续INTENT为1002–1025共24个，前23有原COMMIT和step，1025仅有完整INTENT，没有COMMIT或step。pending1025记录成功更新1024/attempt1025，原硬件step是否完成保留UNKNOWN。原快照、24份梯度、23组提交/步骤及退出记录共80文件约1.744GiB，已只复制到本地私有封存位置，每份源/副本SHA相同；没有修改源文件或新增模型调用。

接续调用冻结原driver/fit/journal，物化24个既有梯度事务（其中uncommitted1），首个新增前向从attempt1026开始；不重算这些样本的训练前向，不新建初始化轨迹，也不把物化加进逻辑成功更新预算。原6个COMPLETE直接复用，尚未启动的登记单元继续原矩阵。1100次成功更新的源验证已实际完成。原pending1025全状态没有保存，不能宣称与旧硬件状态作了全张量逐位比对。

新的接续主进程与等待队列用DETACHED_PROCESS和CREATE_NEW_PROCESS_GROUP启动，队列实测无控制台；这是进程隔离措施，不是已查明中断原因的证据。代码副本 `CONTINUATION_DRIVER.py` SHA为 `263e3b5761116951c4d92d0d6153e9975469241d6ebf0752aa65e529a2b107d3`；`TELEMETRY_RECOVERY_QUEUE_V2.py` SHA为 `d2e586d5e6cc46fabfd3f40e6da7086fba1c3641afd169a0be6276873cab2ea6`。原9a兼容包装和原执行锁均未修改。v2只在新主进程退出、其他11个COMPLETE、原12个BEGIN、仅HUST已知遥测失败且无封存/新目标结果时，调用同一HUST恢复器；其他错误停止，不扩大恢复范围。

最终台账必须分别报告这两次真实中断、各自恢复物化及pending不确定性。“未解决失败0”只指最终状态，不抹去历史中断。

## 最终接续结果

本附录前文保留各登记时点的真实状态。之后已完成 HUST/B0 的60步、ISU_ILCC/CP 的24步及资源调度暂停后 ISU_ILCC/BMF 的57步恢复物化，共141步；CP原pending1025的旧硬件执行状态仍为UNKNOWN。第三次暂停、并行授权及零训练导入故障见 `PARALLEL_SCHEDULING_ADDENDUM.md`，三份独立恢复身份审核均已保存，没有新增初始化轨迹。

最终12/12个source训练完成后封存选择，再统一执行12个目标评分。`INDEPENDENT_REPLAY.json` 为PASS，复算395次验证，包含选中模型恢复前向核验；`COMPLETE.json` 为COMPLETE_VERIFIED。总逻辑成功更新39500次、AMP跳过10次，真实数据debug更新0。正式复算没有改变选中权重、选择规则或科学代码。最终证据与限制以 `FINAL_SCIENTIFIC_REVIEW.md`、`SOURCE_ENGINEERING_LEDGER_AUDIT.md` 和原自动研究决定为准。
