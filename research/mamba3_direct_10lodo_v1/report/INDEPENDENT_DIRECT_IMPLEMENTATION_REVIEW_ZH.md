# Mamba3 Direct独立实现审查

审查日期为2026-11-12。状态为`PASS_READ_ONLY_IMPLEMENTATION_REVIEW_WITH_DISCLOSED_LIMITS`。

## 结论与审查范围

**当前实现满足“已认证Mamba3历史编码器＋Direct预测头”的登记定义，未发现需要阻止当前30单元矩阵继续执行的实现错误。** 该结论覆盖源码、冻结身份、既有工程验收和一条真实source训练记录。正式模型的源域封存、目标评价与最终性能仍由后续真实产物认证。

首次核对75份静态依赖源码的SHA，其中64份既有依赖与11份新增Direct文件按实际目录布局连接。公开包装补全7份锁守卫文件后，重新核对当前登记的82份Python源码SHA，15项独立检查通过。新增11文件全部匹配执行锁。另检查原Mamba3初始化认证、当前SPEC、当前工程验收及真实source update1记录。没有启动新神经训练、optimizer更新或完整模型前向，没有读取source预测数组、target数据或checkpoint负载。

CPU检查只对小型合成MSE张量计算数值与梯度，并核查随机数隔离和选模算术。已有GPU工程验收的8项结果被重新核对身份，其GPU运行由原执行阶段完成。

## 架构与信息合同

| 核查对象 | 实际实现与证据 |
|---|---|
| 历史编码 | 调用原`OfficialMamba3Flow.local_encode`，保留共享frontend、局部Mamba3、cycle projection、跨记录Mamba3、norm和mean＋last汇聚 |
| 移除Flow | 新类继承`nn.Module`，构造时排除`generator_f`与`decoder`，构建结束断言两者不存在；新增forward没有调用Flow、生成器或decoder |
| Direct读出 | 128维history summary进入`Linear(128,128)`，输出128个固定query的残差；预测为learned anchor加该残差 |
| Anchor | 原condition pool与state projection仍进入原anchor head，anchor在query预测中只相加一次 |
| 部署输入 | `io.inputs`只传FP32 raw VIQ与bool point mask。真实SOH、寿命、来源、温度及未来标签支持没有进入forward参数 |
| Query | 原128个已知provided-record坐标，101至5000；只接受登记坐标的子集或排列，未使用真实寿命归一化 |
| 输出单位 | 模型声明encoded输出；保存query和anchor后进行原dense插值，评分使用原FP32 native转换再以FP64累加误差 |
| 信息来源 | 数据加载复用原十域role缓存、source scaler、合法标签和mask身份，未重抽划分或拟合新scaler |

实际矩阵为10个LODO来源乘31415、2024、1234三个种子，共30个新训练单元，队列数仍为576。数据坐标继续是前100条加工记录，原始物理循环与上游静态容量phase mask的身份边界保持既有披露。

### 参数与初始化

| 部分 | 参数量 |
|---|---:|
| 原认证Mamba3-Flow | 163,349 |
| 移除的generator_f与decoder | 2,752 |
| 新Direct线性头 | 16,512 |
| 新模型总参数 | 177,109 |
| 相对原模型净增加 | 13,760 |

本对照保留编码器与anchor的共同初值，参数量存在上述差异。它可以检验整体预测头替换的效果，容量与参数化变化共同保留在解释中。

工厂先恢复原认证PM16未训练归档并构造登记的Mamba3，再逐种子核对原Mamba3初始state SHA。新模型保留部分的state SHA与移除未来头之前一致。新增线性头使用隔离CPU随机种子`pcsa_official_mamba3_direct_v1_residual_128`。独立CPU检查确认其初始化确定且不改变调用者的CPU RNG。正式训练在模型与optimizer构造后重新设置训练随机种子，batch排列由独立的seed/epoch/tag生成器决定。

原工程验收检查177,109个参数全部具有有限、非空梯度路径。已保存的真实CALCE/31415第1步记录中，frontend、local、history、direct head、condition pool、state projection和anchor head七组梯度范数均有限且大于0。该步没有为本次审查额外运行。

## 损失、预算与选模

实际目标保持原encoded BOTH多前缀监督。

\[
L=L^F_{100}+L^A_{100}+0.25(L^F_K+L^A_K),\qquad K\in\{40,60,80\}.
\]

主前缀与辅助前缀分别前向，顺序为每个microbatch先主后辅助。辅助cutoff随成功更新按40、60、80轮换，未来query仍为原固定绝对记录坐标。辅助anchor使用对应cutoff的合法source标签。

Query与anchor分母在完整effective batch中先计算，再传给各microbatch。独立检查覆盖支持不均的microbatch拆分，合并损失值及梯度与整batch一致。无效位置在差值运算之前清理，遮罩中的NaN和全缺失监督得到有限零损失。辅助项的0.25系数按真实函数计算通过。

真实source update1使用32块电池、4个microbatch，主/辅助query分母均为764，主/辅助anchor分母均为30，辅助cutoff为40。该记录的梯度有限。

| 设置 | 登记值 |
|---|---|
| 优化器 | AdamW，3×10⁻⁴，weight decay0.01 |
| 外层精度 | FP32，TF32关闭，原官方Mamba3内核保留其BF16/FP32-state行为 |
| 有效batch与microbatch | 32与8 |
| 梯度裁剪 | 1.0 |
| 上限 | 每单元4000成功更新，总上限120,000 |
| 验证 | 每100成功更新，K100 source-validation native point-weighted MAPE |
| 早停 | 原1500步耐心重置及随后10次无改善，最早2500步 |
| Update0 | 不参与选模 |
| 并列 | 原1×10⁻¹²容差，保留较早checkpoint |

新增训练的`configuration`、`microbatch_objective`与`materialize`三个函数的AST与原Mamba3-Flow训练实现一致。独立选模算术检查确认最早2500步停止，以及容差内并列保留较早checkpoint。

## Source封存与target门禁

Source worker依次完成训练和独立source replay。Replay逐份验证所有保存候选的SHA，独立重算选模分数，重演早停及最优checkpoint选择，再恢复selected模型并比较保存预测，容差为1×10⁻¹⁰。

Controller的source阶段以source replay回执作为单元完成条件。全部30份fit和30份source replay通过身份核验后，才生成`SOURCE_SELECTIONS_SEALED.json`。Target阶段在此之后启动。

`evaluate_target`在加载目标数据前调用本轮`verify_source_seal`。本轮`common.load_data(...,'test')`也先验证本轮封存，再调用原role加载器。直接从评价CLI启动target同样经过该门禁。封存绑定30个fit/source replay回执SHA、执行锁和选中权重身份。

新target预测按原合法支持保存，并用独立评分实现与原评分器核对。历史target曝光和三个种子的后选事实在SPEC中明确记录。

## Checkpoint、恢复与私有归档

模型checkpoint独立恢复属于已有GPU验收项目，结果相等。正式引擎保存模型、optimizer、GradScaler、RNG、训练cursor、选模历史及单元/锁身份。每次更新先保存裁剪后梯度INTENT，再执行optimizer step和COMMIT；恢复时从完整checkpoint依次重放未被其覆盖的梯度，恢复原forward后的RNG。

原pending物理步骤无法从COMMIT证明时，代码登记为UNKNOWN。本次审查核对了该静态路径，未注入新的optimizer中断并逐参数复演。模型state恢复的已测范围与optimizer/journal的静态核查范围分别保留。

归档实现核对selected/last SHA，保存初始化、训练history、step、journal与source/target预测，逐成员校验SHA和size，持久化后原子安装。原有文件内容冲突时停止覆盖。原fold scaler、roles与角色回执的自包含复制正由执行代理补充，属于私有归档元数据补全，原训练锁与科学计算保持已登记身份。

## 优势

- 新头直接使用原历史表示，未来Flow生成器与decoder在模型图中完整移除。
- 初始化、batch顺序、loss分母、辅助前缀、source选模及target门禁均有具体源码和身份依据。
- 全部保留模块存在梯度路径，真实source首步已显示七组非零梯度。

## 风险与解释边界

- Direct比原Mamba3-Flow多13,760参数，结果不能单独识别纯容量不变下的头效应。
- Direct残差行没有cutoff处为零的函数约束。独立learned anchor仍受监督，但dense插值在记录100取query101端值，通常不能据此要求它等于learned anchor。正式评分从101开始，原独立anchor字段继续保留。
- 外层FP32配置保留官方Mamba3的BF16内部内核。各算子全部FP32的表述缺乏依据。
- 验证预测会重置allocator peak计数，fit末`peak_gpu_*`限定为最近重置之后的本进程峰值。全训练峰值和独占GPU计算时间需要相应测量。
- 当前82份Python源码通过单独静态快照追溯；运行时执行锁直接守卫其中28份，官方模型文件另由原SHA清单检查。本审查没有把静态依赖齐全等同为所有依赖均受同一运行锁逐次验证。
- 既有加工记录、上游静态容量phase mask、历史种子后选及target研发曝光继续限制泛化解释。

对本次源码计算依赖、损失与门禁结论的置信度高。对尚未完成的全矩阵恢复事件和性能没有新增结论。

## 证据索引

主要依据为新增`model.py`、`train.py`、`losses.py`、`io.py`、`common.py`、`evaluate.py`、`controller.py`、`worker.py`，冻结`EXPERIMENT_LOCK.json`、`SPEC.json`、`ENGINEERING_ACCEPTANCE.json`和初始化认证，以及已有`CALCE_31415_update1.json`。

逐项身份和15项检查保存在`INDEPENDENT_DIRECT_IMPLEMENTATION_REVIEW.json`。独立算术与源码身份检查可由同目录`independent_review_checks.py`重放，其执行不调用完整模型、数据加载或optimizer。

后续实物初始化和实际batch/cutoff逐步匹配的访问范围与结论，见`SAMPLING_INITIALIZATION_MATCHING_REVIEW_ZH.md`及对应JSON。该补充另外读取6份未训练checkpoint，初次审查的零checkpoint负载访问计数保持其原有阶段范围。公开依赖包的执行锁集合覆盖缺口也在补充中明确记录。
