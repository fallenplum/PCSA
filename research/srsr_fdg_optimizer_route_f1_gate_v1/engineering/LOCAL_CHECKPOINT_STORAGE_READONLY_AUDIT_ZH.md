# Checkpoint 存储迁移只读审阅

## 结论与身份

当前实现与已保存的 Linux 测试证据中，未发现阻止按既定流程执行单例迁移的具体工程缺口。置信度为高，适用于下面核验过的源码和测试覆盖范围。

- helper SHA256 为 `48a7c1ea995c49af8c3ce75ebbafd580c260978397e4f75604677d2faf21bb2f`。
- test SHA256 为 `35ba14c60ffcfec0deafe87c98e7982506f1cbeafa3bcbed43a4042aa125c260`。
- 已读取本地 Linux 与服务器 Conda 验收回执，两者均为 10 项通过、0 失败、0 错误。服务器回执为 0 跳过。
- 审阅仅涉及私有 IO helper、测试与已有回执。本审阅未调用 SSH、进程信号或训练，也未修改科学源码与已登记的三个训练后 driver。

## 已修复的硬缺口

1. `RENAME_EXCHANGE` 成功后目录同步失败，异常分支依据真实 device、inode、mode 和节点类型判定交换位置。双向故障注入分别验证迁移前恢复原目录，以及还原失败时保留最新 SSD 内容。
2. `prepare` 与 `transfer` 使用私有目录内的排他 `flock`，第二个并发操作在复制和交换前拒绝执行。
3. CONT 异常保留原 PID、start ticks 和实际进程状态，pidfd 关闭幂等。恢复调用前转移引用所有权，避免异常分支重复恢复与重复关闭。fixture 验证失败进程身份保留、原错误保留及无重复关闭。

协调器与 finisher 同时核验实际脚本路径和 SHA。主调度状态为 RUNNING 时，必须存在认证且已暂停的当前协调器。原资源接管协议持有的旧父进程保持原暂停归属。

## 已覆盖的关键操作

- 真实 Linux 同 PID、同 start ticks 继续执行，包含已关闭但等待原子重命名的 incoming 文件，复制前后 checkpoint 计数一致，最终恢复最新普通目录。
- 检测 writable FD 与共享可写 mmap，持有写 FD 时仅对对应 worker CONT 后重试暂停。
- 暂停期间整树 SHA 与字节身份核验，恢复后保留原训练 ledger。
- 交换前后异常、迁移和还原方向的目录 fsync 故障、排他锁、缺失当前协调器、CONT 异常以及错误脚本 SHA。

fixture 使用合成 JSON checkpoint 计数和真实 Linux 文件/进程操作。其覆盖范围包括原子命名空间操作和进程继续执行。真实 PyTorch checkpoint 的读取、当前 fits 内容和节点存储条件仍由现场预检核验。

## 执行边界与恢复要求

方案的优势是保留 worker 的内存状态、PID 和原逐更新 checkpoint 写入方式，避免重放优化器更新。主要风险集中在迁移期间的进程控制、命名空间交换和节点故障恢复。

- 父代理报告服务器同 Conda fixture 和真实数据目录 exchange probe 已通过。该现场结论来自父代理执行记录，本审阅直接读取了下载的服务器 fixture 回执。
- 现场应再次核当前 helper 身份和 PREPARED 状态，使用精确认证的当前协调器、finisher PID 执行单例 migrate。确认 `ACTIVE_LOCAL_SSD`、所有本次暂停进程继续运行、最新 checkpoint 继续推进，并保留 durable journal。
- 硬杀 helper 或节点掉电后的恢复需要结合 journal、实际 inode 拓扑和精确 PID 身份处理。遇到 FAIL_CLOSED 状态应保留现场并检查，恢复不能依赖过时的原目录备份。
- 本地存储是否为 NVMe 由现场挂载与设备检查确认。原训练器的掉电耐久性仍遵循其已有保存语义。
- 全部源训练及条件式 generic 写者退出后，应复制和验收最新 SSD 全树，完成 `RESTORED_PHYSICAL_FITS`，确认 fits 为普通目录且无遗留 staging symlink，再生成最终归档。
- 最终成本表应单列存储维护的暂停时长，保留原 fit-loop 计时范围与维护 wall time 的差异。

本审阅保留工程恢复限制，当前证据支持进入已登记的 IO 迁移操作。
