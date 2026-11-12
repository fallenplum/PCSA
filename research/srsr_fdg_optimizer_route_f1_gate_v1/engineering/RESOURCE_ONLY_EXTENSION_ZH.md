# 已冻结研究的资源扩容实现与验收

## 当前完成范围

已实现Linux资源协调器及真实父子进程fixture。当前没有连接SSH、迁移服务器协调器、启动新训练或向真实训练进程发送信号。服务器实际迁移需由主执行者独立读审后运行，并以运行端回执认证。

本次新增文件位于private。204份冻结科学源码及三个已登记后处理driver均保持原值。资源协调器调用冻结的source_plan、read_complete及common接口，沿用原候选矩阵、选模规则、seed、客户端数据、loss、每单元200轮和全部更新预算。原始90模型及条件式generic范围没有扩大。

## 资源配置

拟将GPU资源列表由0／1／6扩为0／1／6／2／4／7，各4个worker槽。已有任务按迁移当刻的实际gpu、lane和PID占槽，先前完成的attempt全部保留。仅从冻结planner的pending列表中启动从未attempt的unit。

```text
python resource_controller.py --root ROOT --adopt-controller-pid 431704 --gpus 0 1 6 2 4 7 --slots-per-gpu 4
```

## 进程交接边界

元协调器以module、工作目录、PID starttime、pidfd和SIGTERM默认处置认证。只在观测到明确nanosleep wait channel后请求SIGSTOP。STOP确认后，再要求实际子进程集合与持久化active-attempt PID集合完全相等。

各worker必须具有原parent PID、相同starttime、准确训练module及原row-json。这个集合检查用于发现“协调器刚spawn新worker而ledger未落盘”或“已reap worker而ledger未更新”的窗口。最多重试三个窗口，每次失败先CONT旧协调器。达不到一致边界则退出并恢复原协调器。

SIGSTOP仅发给元协调器，训练worker持续执行。原CONTROLLER字节、SHA、父PID identity与cmdline、各活跃worker identity在成功交接后保存到私有迁移记录。

## 退出码与attempt记录

新协调器对原worker调用ExistingProcess.poll。旧parent保持STOP，已退出的原worker作为zombie保留。代码读取Linux/proc/stat字段52的原始wait status，并通过os.waitstatus_to_exitcode得到真实退出码。原始wait status及解码结果逐个保存。

没有依据COMPLETE标记推断exit0。原attempt不追加副本，原started_unix保持原数值。新协调器只为原planner中从未attempt的新unit添加attempt。

待全部接管的worker实际退出并记录后，先向原parent的pidfd发送TERM，再发送CONT，确认仅元协调器退出。新协调器继续管理其自己创建的worker。旧parent的训练子进程在此时均已退出，不发送任何worker终止信号。

## 本地真实Linux验收

在已有Ubuntu WSL、Python3.12上完成3项测试，0项跳过、0项错误、0项失败。

- 真实旧parent暂停后，两个子进程继续执行并分别以0和3退出。代码真实读取wait status为0和768，解码为0和3。
- 新协调循环没有重启这两个已attempt的unit，attempt总数保持2，原started_unix全部保持。
- 待子进程完成后，TERM加CONT使旧parent以−15退出。真实训练进程信号数为0。
- 额外未入账child的真实fixture使迁移连续三次被拒绝，原parent恢复执行，两个child仍归原parent所有。
- 对原started_unix的修改会被前缀一致性检查拒绝。

该fixture中的exit3是刻意创建的微型子进程结果，未计入正式神经训练失败。验收没有访问真实模型、数据或服务器。

## 优势与风险

优势是保留正在执行的神经训练、原sample顺序与成功更新进度，只扩大协调器可用槽位。历史试跑和失败记录保持。

风险集中在Linux进程生命周期。pidfd、可读/proc、可验证的parent／child身份和默认SIGTERM处置均是此交接实现的运行依赖。若新协调器或主机被SIGKILL，尚未观测的退出状态可能丢失，恢复时必须如实保留未知，不能用selected权重补造退出码。资源协调器本身发生可处理异常时停止新增任务，尽量排空已运行worker后记录工程失败。

这项修改不构成新的联邦算法或新科学结果。资源扩容也不改变已有目标域研发曝光。

## 初次Linux验收文件身份

- resource_controller.py SHA256为`daf4606f6caf9a5d6e367c658314364437b3ce7c939dc4c12d1362ffa38723f1`。
- test_resource_controller.py SHA256为`0daf1b0ee7066ad0a046b5b8505327618a9744c042ac8cade79204f59b453e5e`。
- 真实Linux验收记录为`RESOURCE_CONTROLLER_LINUX_ACCEPTANCE.json`。

三个后处理driver的当前SHA分别为finish的`4666a1d1a321ea1d94a17c6ad631f0493ba17da02bfb6d589428d3ab500f6eb2`、source机制的`5359d9c22808c548ec58db3d5130bf890215fbfc5470e5f67bf9b03f3460eb92`和评价的`b16d0ae6cb40e31fdf6c5b5d740cf32f266fb7e09d337f6e8d6fe95c75a3eb41`。

## Python可选API兼容修订

主执行者报告，服务器首次实际迁移在任何信号发送前被安全拒绝。服务器Conda Python3.11.9没有编译os.pidfd_open及signal.pidfd_send_signal，内核为5.15 x86_64。原协调器与神经worker继续运行。该运行端状态在本子任务中依据主执行者报告登记。

兼容修订优先使用Python native wrapper。缺失时，仅在Linux、x86_64、64位指针ABI下调用libc syscall434的pidfd_open及syscall424的pidfd_send_signal。所有原PID身份、睡眠边界及退出码检查保留，ENOSYS等内核错误原样抛出。代码没有数值PID信号降级。[Linux5.15官方系统调用表](http<PRIVATE_ABSOLUTE_PATH>

本地WSL新增强制隐藏两个native API后的同组真实父子fixture，修订后8项测试全部通过，0项跳过。两种路径均得到真实子进程0和3退出、相同attempt与started保留、额外child拒绝及旧父恢复。另覆盖ENOSYS传播和非x86_64拒绝。服务器Conda上的同fixture仍需由主执行者实际运行并保留独立回执。

修订helper SHA为`d05e3b0198f2fc482ce4370effbb311a4e37467af8bbde9461bbe96109d86a40`，测试SHA为`5fcdf446d6059d206319381592285fc3033b80c7d905816f485bf937bb87ac89`。初版daf文件、初版测试及原验收均以PRE_SYSCALL_COMPAT名称原字节保存。修订没有改变204份科学源码或三个已注册driver。
