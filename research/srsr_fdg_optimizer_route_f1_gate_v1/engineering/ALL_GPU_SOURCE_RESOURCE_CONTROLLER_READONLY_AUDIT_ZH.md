# 八卡 Source 调度扩容只读审阅

## 结论与绑定身份

当前 wrapper 中未发现阻止部署的具体科学协议或工程恢复缺口。置信度为高，限于源码与已读取的 fixture 证据。其修改范围为 GPU 槽位容量和对应协调器身份，既有 source 任务与选择规则继续复用认证实现。

- wrapper SHA256 为 `e1d114a6e839b981f1a4cbf3bfe7f007dab075f7850a344607652d06a4d177ec`。
- 当前 test SHA256 为 `c239eeb5a30d0f58bff10f31473436698350a422c5268055f2a6f6c462e8f5c3`。
- 任务初始消息所列测试 SHA 为 `ebdcd84043a3a46b565125a7578e6237b636f260dfc97c6dfbb86460ab1a535c`。现存验收回执与当前 c239 版本一致绑定，已向父任务报告该身份更新，服务器验收应使用当前同字节版本。
- 已读取当前本地 Linux 验收回执，11 项通过、0 失败、0 错误、0 跳过。当前测试包括重载既有 45 行 dependency ledger 后逐行保持一致的回归。

## 关键核对

1. wrapper 导入时核验 partial helper 的 `1079934a3bfa864fca64dfa94f9b9bca35317590d088319feecfcd7718e3ef1d`。原 partial runtime 继续认证 204 份科学源码与三份已登记 driver，新 runtime 另绑定 wrapper 的真实 SHA、八卡列表和旧 runtime SHA。
2. `released_generation` 在构造旧父引用和打开 pidfd 之前要求上一代 partial 迁移有确认释放记录，并要求其状态为真实 TERM/CONT 后退出、训练 worker 信号数为零。冻结当前协调器后再次验证该记录。
3. 旧父仍按实际 partial 脚本路径、SHA、root、cwd、默认 SIGTERM 和 start ticks 认证。快照、实际子进程集合、退出码、attempt 前缀及去重继续使用原 d05 代码。新增 GPU 为 3、5，总槽位固定为八卡各四槽，原活动槽位必须包含在新集合内。
4. source 计划继续使用原 107 `ReadyPlanner`。原 dependency ledger、90 个主任务、36 个 formal、各任务完整 row 和 source 选模依赖沿用原定义。没有新增科学候选或目标域读取路径。
5. 新迁移记录保留旧 CONTROLLER 与迁移记录的原字节、SHA 及历史路径，当前 helper 身份记录为 wrapper 的真实 SHA。
6. 存储恢复显式将新 wrapper 路径与 SHA 传入原 107 适配工厂，底层继续加载并认证原 48a 存储实现。FD/mmap 检查、暂停归属、排他锁、整树验证、原子交换与异常恢复逻辑继续复用。

## 测试证据与边界

当前 11 项测试复用了此前八项计划与进程/存储 fixture，并增加前代未释放拒绝、runtime 身份篡改拒绝和 partial 脚本父进程八卡接管 fixture。真实 Linux fixture 保留原 attempt 与 started 时间，观察子进程真实退出码 0、3，旧父退出码 −15，重复派发数和训练 worker 信号数均为零。

方案优势是释放额外 GPU 槽位，并保留同一训练合同。风险来自真实硬件争用、协调器提交后的外部崩溃，以及本地存储恢复过程。fixture 的 32 槽位验证属于调度容量验证，未执行 32 个真实神经训练任务。

部署顺序应为同字节服务器 Conda 验收、runtime 登记核验、前代释放状态确认、精确当前 PID 单例 adopt。之后保留同 PID、原 attempt 前缀和新任务 row 的实际记录。提交后若协调器外部崩溃，需要结合真实进程与 ledger 恢复。最终回迁使用新 wrapper 的显式存储恢复入口，确认最新普通 fits 目录后再归档。

本审阅只读取私有源码、测试和已有回执，仅新增本文件。未连接服务器、发送信号或修改其他代码与数据。
