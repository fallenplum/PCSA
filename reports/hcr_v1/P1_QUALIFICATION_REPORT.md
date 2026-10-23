**HCR v1 P1真实资格完成，尚无正式效果结论**

最初28份精确代码、测试、方案、P0结果和P1锁已在 `3f1d08e416b93884ce668cb0916ff14c95b035c1` 推送fallenplum/PCSA的独立分支 `codex/hcr-v1` 并核验远端。P1随后一次执行，外部父进程实际观察exit0。执行锁SHA `39a6cb2bd533772b37de668558d3ef01c2979d240d17974804a5045623f9e49d`。

**预算与源读取**：仅HUST任务原train前4节，混合K=1/10/50/100，确认早期标签与observed SOH完全一致、合法数值有限。相同4节重复用于硬件探测，不增加真实队列。当前任务val/outer数值、旧权重/预测读取均0。本次optimizer attempts=44、真实completed=44、failed/skipped=0，剩余额度156不自动花费；新正式fits=0。调试权重及完整checkpoint保留本地审计但禁止复用于P2。P0两折全部mask资格不等于本轮4节数值资格覆盖全部source，正式planner须另外对全部source运行同一合法值/早期标签检查。

**工程结果**：四核心臂都是914,435参数，完整初始state hash逐位一致；五臂共同history/fusion的初值hash一致。桥接为64,650,504参数，含原active大head，容量与核心明显不同，不能用桥接作反馈单因素解释。static第三输入恒0，仍不称有效容量完全相等。两次更新各自step前的unscaled梯度在history、attention、state、q head有限非零，记录与实际step数对应；不是第二步后的额外backward重算。

硬件为本地RTX4060 Laptop 8GiB；固定query chunk1000、checkpoint保留RNG、FP32权重与FP16 autocast，q/anchor/state差/G/累加均FP32。32/64/128/256四个microbatch探测均通过，取预声明范围内最大的256；正式effective batch仍512，两microbatch按全局有效点和各尺度支持归一化，不能直接平均microbatch均值。含实际AdamW状态的五臂峰值reserved最大3,021,996,032字节，低于预声明4.5GiB阈值。没有为某臂单独降配。

A11固定训练小样本的dropout关闭总损失由0.169119835降至0.068758391，只表示可拟合这个batch，不能当泛化提升。真实首batch旧式pooled point手算与新native缩放公式最大差5.96e−8，native/encoded预测roundtrip最大差0。自生成checkpoint保存后，真实内存连续路径与磁盘恢复副本各执行同一个后继更新，模型、预测、AdamW tensor/非tensor/param_groups、scaler和Python/NumPy/Torch CPU/CUDA RNG均一致；该结论仅限这一固定后继，不扩大为任意恢复保证。仅反序列化1份自己生成且SHA绑定的调试checkpoint，没有读取旧模型权重。

**P0旧validation诊断**也已一次执行exit0。四个旧CPTransformer单元全部先核manifest/legacy split rebind与完整K1..100身份队列，再读取196个K100预测/目标/mask行；身份行各19,600，联合唯一验证电池56，任务队列重复不是独立样本。outer数值/权重/模型/optimizer均0。固定各时距、水平偏差、窗口中心化误差全存匿名聚合，仅描述旧无SOH模型，不据此改HCR模块、窗口、loss或阈值。最大绝对索引4999对应K100的tau4900，末窗名tau2501..4999保留但可支持终点只到4900，不延长预测网格。

优势：直接验证单位、处理后前缀边界、真实梯度、统一显存、损失分母与状态恢复。风险：4节来自单一源任务，P1训练下降不是效果证据；L原始加工因果性仍未认证；桥接更大head和核心query/池化重构不能一并归因反馈。当前P2正式完成/失败/已启动均0，20次清单、全部source数值资格及正式执行锁发布后才可开始。P2结束必须按方案停止；P3/P4/Mamba和outer不自动执行。
