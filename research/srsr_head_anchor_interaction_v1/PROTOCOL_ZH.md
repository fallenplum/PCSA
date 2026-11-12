# SRSR、预测头与 anchor 短路径配对实验

## 问题与比较

既有 Mamba3-Direct 优于 Mamba3-Flow，SR-111-Flow 优于既有 SR-111 Query-MLP。这些排序涉及不同编码器和预测头，尚不能据此确定 SRSR 与 Flow 的交互。本轮补齐 SRSR 开关与 Flow、原 Query-MLP、Direct 三种预测头的六格矩阵。

Direct 严格复用已经登记的 128→128 线性残差头及其初始化键。它读取 mean＋last 的128维历史汇聚，保留原 learned anchor，删除未来 generator 和 Flow decoder。Query-MLP严格复用旧50→22→1共享查询读出，保留原16维状态、条件和 generator。

预测头改变了瓶颈、函数约束和参数量。交互结论适用于这些完整实现。SR111／SR000 Direct 均为114,285参数，Query为100,517参数，原Flow为100,525参数。

## Anchor 短路径

Raw 分支从原source-train仿射标准化的R和mask读取32维摘要，分为最早20条与当前cutoff前最后20条，各自按两个原相位统计三通道均值、标准差、合法点比例和合法记录比例。摘要使用FP64中心化统计，再转FP32。相位名称沿用原缓存定义。

两层32→16→1 GELU网络产生encoded SOH校正，最后一层权重与bias为零。预测anchor等于原anchor加校正，未来仍使用原Flow相对变化公式。Deep控制使用同样的545参数、相同初始化，以冻结定义的state16＋condition16作为输入。两组原101,070参数全部从认证未训练初始化联合训练。训练后的变化量也可能改变。

原SR-111已经通过内容、门控、残差及路径长度读取原始尺度。Raw短路径提供同信息下的不同访问路径，没有扩大部署输入。BOTH目标的future与anchor损失都会监督新增分支。额外保存base anchor与delta，仅用于分解及固定新权重的关闭校正诊断。

优势是保留已有复杂历史表征，并为绝对水平校正提供短路径。风险是额外校正可能强化来源相关性，或者与原变化量相互补偿，因此必须与Deep控制比较，报告逐域、anchor、变化量、近远端及全轨迹结果。

## RLinear-VIQ

固定官方RTSF提交 `0fec00104f754f4fbf795b9b4da5fa2459b32e76` 的RLinear运算。每记录900个VIQ值与300个mask形成1200维输入。原RevIN、dropout、共享100→129时间Linear、RevIN逆变换后，用共享1200→1读出映射至encoded SOH。第0槽预测anchor，余128槽为固定未来query，共16,630参数。

RevIN保留官方普通统计，包含清理后的padding。原官方trainer的test逐epoch读取不沿用。本任务采用同一FAIR BOTH监督、优化器与source选模，属于显式的VIQ-to-SOH任务及训练适配。原始代码、提交、运算与差异见文献审计。

## 数据与训练

576块电池，十域LODO，31415、2024、1234三个既定种子，部署输入为前100条provided records的VIQ及point mask。物理循环映射尚未认证。原source划分、R与N缓存、scaler、合法监督、上游静态容量phase mask披露、128个query和dense评分全部保留。

六个登记配置形成180格。四个SR000-QUERY／seed2024旧四域单元经实现、初始化、数据与选模认证后复用，故本轮新增176次正式训练，上限704,000次成功更新。另复用90个既有Flow／SR111 Query模型，主评价共270单元。所有新模型端到端从未训练认证初始化起步。

每单元AdamW、lr=3e-4、wd=.01、FP32、batch32／micro8、梯度裁剪1、最多4000成功更新。每100更新验证，沿用1500步重置及其后10次无改善规则，最早2500步停止。update0不参与选模。原BOTH encoded MSE及完整effective-batch合法分母不变。

176个新增source训练、source候选数组重放与selected恢复全部封存后，统一执行新增target预测。既有结果已有研发暴露，所选种子也存在历史target选择，条件区间不构成独立盲测证明。

## 预登记统计

主要交互为 `(R000Flow−R111Flow)−(R000Direct−R111Direct)` 及对应Query差值。正值表示SRSR增益在该Flow实现中更大。先对同电池三个已拟合种子风险平均，再对域内电池平均，最后十域等权。报告普通95%区间，以及两项交互的97.5%校正条件区间。固定域内配对电池bootstrap10,000次，随机种子20261112。

同时报告global电池等权、逐域逐种子、原六窗口、同电池近远端、anchor与变化量MSE及交叉项、改善比例和负向来源。AnchorRaw与Deep、原SR111Flow分别比较。不得根据target修改候选、加种子、调整摘要或调参。

## 完成标准

全部登记训练及复用认证、source封存、统一target评分、独立复算、完整E盘私有归档和中文结论完成后结束。公开代码、固定规格、初始化与执行认证摘要、脱敏聚合结果推送至独立分支。原始数据、逐电池身份与标签、checkpoint、凭证及私人绝对路径留在私有工件中。
