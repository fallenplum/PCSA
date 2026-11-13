# Source 依赖就绪调度独立只读审阅

## 结论与身份

当前实现中未发现阻止部署的具体科学协议或工程恢复缺口。置信度为高，依据是已核源码、冻结计划的逐项比较，以及已保存的合成任务与真实 Linux fixture 证据。真实训练接管由父任务执行。

- 新 helper SHA256 为 `1079934a3bfa864fca64dfa94f9b9bca35317590d088319feecfcd7718e3ef1d`。
- 测试 SHA256 为 `58e6c9a9dffcd14121ca458d992ab89f700dec7acf02951e8e101268da98bfbf`。
- 原资源 helper 绑定 `d05e3b0198f2fc482ce4370effbb311a4e37467af8bbde9461bbe96109d86a40`，原存储 helper 绑定 `48a7c1ea995c49af8c3ce75ebbafd580c260978397e4f75604677d2faf21bb2f`。
- 已读取本地 8 项 PASS、0 跳过回执及测试代码。父任务另报告服务器同 Conda 隔离 fixture 为 8 项 PASS、0 跳过、1.494 秒。本审阅未连接服务器，也未发送进程信号。

## 科学协议核对

`ReadyPlanner` 先调用冻结 `source_plan`，再补充依赖已完成的非 FedAdam 行。共同 SGD 学习率仍由相同四格 source 分数均值及原 `min` 决定，Adam 仍使用原 `best_candidate`。正式行的 `selected_round`、proxy unit 与 receipt SHA 均来自该种子自身已完成的 source proxy。

FedAdam 候选继续使用原规则。部分就绪阶段没有补造 server 学习率或完整 source choices。提前运行的范围为三折的 15 个第二种子 proxy、15 个首种子 formal，以及随后各自 proxy 完成所释放的 formal。训练模型、数据、初始化、损失、采样键与更新预算沿用冻结实现。

每个早派发行保存完整 row、row SHA 和依赖 receipt SHA。重复出现时逐键一致才接受。原屏障解除后，每次计划生成均逐键比较原计划中的对应行。fixture 完整模拟最终 90 个任务与 36 个正式任务的逐行等价，没有执行真实神经训练。

最终 `require_final_equivalence` 位于原 `coordinate` 写入 PRIMARY 后。当前实现下，36 个正式任务必须包括三折双种子的 FedAdam 行，因此各折原计划已经完成候选选择，并已在此前的计划调用中逐行核验全部早派发行。该顺序在已核不变量下没有可触发“先写成功再发现早派发行不一致”的支持输入路径，当前无需为它修改已验收字节。

## 进程与存储恢复核对

- 旧协调器通过完整脚本路径、SHA、root、cwd、默认 SIGTERM 和 pidfd/start ticks 认证。接管复用原睡眠窗口暂停和实际子进程集合核验。
- 原 active、成功、失败 attempt 均参与去重。原 `started_unix` 和不可变 attempt 前缀保留。已有 worker 保持原 PID，真实退出状态由原已暂停父进程保留的 `/proc` 状态解码。
- 接管前保存旧 CONTROLLER 与 RESOURCE_MIGRATION 原字节及 SHA。上一代旧父已释放才允许新代提交，最新记录指向此次暂停的旧协调器，历史链保留。
- 新协调器存储适配显式认证新脚本路径与 SHA，在新加载的私有模块内替换协调器身份入口。worker、finisher、原暂停归属、FD/mmap 检查、排他锁、全树 SHA、原子交换及异常恢复继续调用原 48a 实现。
- 第八项真实 Linux fixture 覆盖新脚本身份拒错、同 worker PID/start ticks 从 step 0 继续到 2、最新整树 SHA 一致，以及最终恢复普通 fits 目录。

方案优势是解除无科学数据依赖的空等，同时保留全部任务与选择规则。风险集中在协调器提交后的外部崩溃恢复，以及并行运行带来的实际耗时变化。

## 部署与保留边界

使用已登记 runtime spec 与当前精确身份执行单例 adopt，保留原 active GPU/lane 槽位。之后应核验旧 attempt 前缀、新协调器运行状态、原 worker PID 和后续新增任务完整 row。源选择与必要诊断封存顺序继续遵守原 driver。

新协调器提交后若外部崩溃，需结合真实进程、ledger 和迁移链恢复，不能盲目启动旧协调器。最后从 SSD 回迁应使用新 helper 暴露的显式存储适配入口，确认普通 fits 目录和最新完整内容后再归档。

调度等价保证的是冻结任务、选择依赖与计算合同。实际并发时序、GPU 干扰及耗时需要保留真实执行记录。本次审阅未修改新旧 helper、科学源码、三个 driver 或任何数据。
