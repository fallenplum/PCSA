# 资源协调器独立只读安全审阅

## 审阅结论

当前`resource_controller.py`的SHA256为`daf4606f6caf9a5d6e367c658314364437b3ce7c939dc4c12d1362ffa38723f1`。在正常进程生命周期和单一协调器接管的条件下，未发现阻止本次扩展到GPU 0、1、6、2、4、7、每卡四slot的具体硬故障。

本审阅读取helper、冻结的原controller与process_lock实现，以及已完成的WSL Linux fixture记录。没有SSH连接、发送信号、读取实际GPU或服务器进程，也没有修改脚本、数据或运行状态。旧父PID 431704及14条attempt、12个active worker来自主代理提供的时态快照。实际集合由helper在迁移时重新核验。

代码路径审阅置信度高。服务器现场身份及资源状态需由主代理实际确认。

## 身份及信号边界

| 检查 | 当前实现 |
| --- | --- |
| 旧父身份 | 核验`-m`模块、cwd、start_ticks、默认SIGTERM处置，并持有pidfd |
| STOP时点 | 等待原父为S且wchan属于nanosleep，再发送SIGSTOP并确认T状态 |
| STOP后的状态 | 重新读取原子CONTROLLER字节与真实children集合，要求active ledger PID集合完全一致 |
| 原worker身份 | STOP前核验PPid、train模块、完整row-json和start_ticks，STOP后再次核验 |
| 动态集合 | 接管读取冻结边界的实际ledger，无写死14/12计数 |
| PID复用 | 旧父信号使用pidfd，worker观察要求原start_ticks与PPid持续匹配 |
| 子进程信号 | 正常路径只对已认证的旧父发送STOP、TERM及CONT |
| 旧父释放 | 保持STOP直至全部adopted worker的真实退出被观察，然后TERM再CONT并等待pidfd可读 |

检查nanosleep到发送STOP之间仍有调度时序窗口。冻结后的ledger、children、row和start_ticks复核会拒绝该窗口中出现的新worker或状态不一致。捕获失败会恢复原父，并有限重试，三次失败保留错误并退出。

## 真实退出及attempt前缀

`ExistingProcess.poll`要求旧父仍处于STOP。旧父保留已退出子进程的zombie，helper从`/proc/pid/stat`字段52读取raw wait status，通过`os.waitstatus_to_exitcode`解码。字段索引在comm右括号后重新定位，避免进程名空格造成错位。

已读的`RESOURCE_CONTROLLER_LINUX_ACCEPTANCE.json`绑定同一helper SHA。三个真实Linux fixture全部PASS、跳过0项，真实子进程退出0和3分别产生raw状态0和768，旧父最终退出−15，worker信号0，原started_unix和attempt数保持，额外未登记child会拒绝迁移并恢复原父。

原有已完成attempt要求逐字段保留。原active attempt仅允许更新exit_code及completed_unix。新协调器复用这些条目，adopted模型不会新增attempt。真实退出观察另存迁移记录。

## 新任务分派与实验身份

新协调器调用锁内原`source_plan`及原`read_complete`。全部204份科学源码及source artifact身份在接管前认证。数据、源目标、初始化、batch采样、辅助前缀、选模和每单元预算仍由锁内代码决定。

pending先经过原done-or-failed规则，再用整个attempt前缀的unit集合过滤。原active及completed单元均被排除。原planner本身按unit去重，slot填充每次pop一项，正常路径下同一新unit只启动一次。派生source选择继续由冻结公式计算。

接管前检查新GPU/slot集合覆盖原active占用，避免错误CLI参数在commit后留下旧父STOP。迁移仅增加可并发的slot，不增加模型配置或更新预算。

`resource_controller.lock`采用排他非阻塞文件锁，约束该helper的并发实例。旧controller的原始unfinished-attempt保护仍存在。

## 恢复范围和风险

优势是保留旧父对子进程的所有权以获得真实退出码，并通过独立迁移快照、完整attempt前缀和source planner身份避免把恢复误作重训。

当前恢复需要保留以下限制。

- 迁移commit后的新协调器若遭外部杀死或崩溃，旧父会继续STOP。新增worker的父进程也已经不同。再次执行同一旧父接管命令无法直接恢复全部active集合，需要先清点真实proc、迁移快照和ledger。
- 新worker的Popen到循环末ledger落盘之间存在短暂窗口。此时若新协调器被硬杀，可能出现尚未写入ledger的新worker。恢复时必须核实际进程，直接重启原controller可能重复启动同一单元。
- 捕获到普通调度异常时，helper停止新增dispatch并等待已知worker完成。若连进程观察也持续失败，需主代理接管工程恢复。原NNworker保持运行。
- WSL fixture覆盖旧worker接管、真实退出、额外child拒绝及前缀保护。生产的新GPU可用显存、其他用户负载及长时协调器崩溃恢复没有由该fixture证明。

这些是当前协调器的恢复边界。服务器现场没有报告上述故障，因此本次正常迁移可继续。迁移commit后应让helper独占调度，旧父的CONT由其在TERM之后执行。

## 建议操作顺序

1. 在服务器核对helper SHA与已测SHA完全一致，核验431704当前模块、cwd、解释器及默认SIGTERM处置。核对新GPU资源和原slot集合。
2. 用detached进程、独立日志和DEVNULL stdin启动helper，传入原ROOT、旧父PID及完整GPU列表，每卡四slot。
3. 等待`RESOURCE_MIGRATION.json`生成。核验冻结snapshot SHA、当前active实际集合、adopted数及原attempt前缀。旧worker的start_ticks应保持原值。
4. 核验新增attempt只对应此前从未attempt的unit，新worker出现在追加的slot上，204科学源码和三个已登记driver SHA保持。
5. 在原adopted worker逐个退出时保留真实raw/decoded退出记录，待全部结束后核验旧父TERM+CONT释放记录。期间由唯一新协调器分派。
6. 后续由既有finisher按原source全部完成条件继续诊断、条件式generic控制、封存与统一评分。

如果新协调器发生异常，应首先保存真实PID/PPid/argv/start_ticks及当前ledger。恢复应依据这些证据实施，避免盲目解除旧父STOP。
