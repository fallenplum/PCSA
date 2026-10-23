# Native曲线探针：训练纯函数与独立合成优化资格边界

2026-10-23。**新增训练纯函数和预算门禁资格脚本已经实现；最终19项新增合成测试通过，实际optimizer.step为0。独立8步资格尚未运行，不存在本文件授予的真实数据、权重或正式训练资格。** 旧model/锁/acceptance与旧阶段优化额度均未修改。

## 当前精确源码与已执行范围

|新增文件|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/native_curve_probe_training.py`|`9a19a6ac5a9826ff7e2b29b60b6d910e6d4a04fbd247859da56579268a880e51`|
|`scripts/autonomous_research_20261020/qualify_native_curve_probe_optimizer.py`|`facc1b72675aa5b40ebaca57149551be3244ec82dd707f9ef743c609ceda04ff`|
|`tests/test_native_curve_probe_training.py`|`f07bdf24bcd5732cb916513ce1bc4a09c5a8c06b989a2dd88f021e53cb079c13`|

新测试首次19项通过，6.25秒；随后为新增post-step有限性守卫和直接检查AdamW默认配置的断言修订，再执行同一19项，最终19项通过、6.52秒，进程exit0。两轮是38个测试实例执行、19项不同实例，不是38个独立测试。两轮均只人工张量forward/backward/参数归属与shape测试；构造一个空state的AdamW，没有调用或mock optimizer.step。没有真实数组/checkpoint读取、source调试、正式拟合、scaler拟合或风险评分。源码AST解析也通过，不等于运行资格脚本。

测试覆盖原128-query loss的先mask再差与真实有效分母、unsupported NaN、空监督清梯度/跳过、初始零头数据梯度、clip1、base frozen/eval/no gradient、三模式初始base等价、预测四字段白名单、非法shape/dtype/有效NaN、训练参数归属和AdamW空state。它们不证明optimizer更新后的学习、磁盘恢复或真实输入/身份。

## 训练纯函数的职责

`predict_queries`只接受CPU tensor映射，键集合恰为`S/RAW/point_valid/z100`，其中S必须为100维；target、mask、role、ID等额外键一律拒绝。外部runner须明确摘取并转换四项，不能直接把带标签训练包交给预测器。每次内部固定batch32，返回base/fused/residual三种128-query输出；不做dense插值、目标解码或评分。mode只经既有`numeric_slots`更换Z/C/F数值，原点支持完全保留。

`backward_batch`不调用优化器：验证完整trainable归属、清梯度、前向，再直接复用未改的旧`masked_query_mse`。有效NaN或非有限loss/gradient失败；无监督则清空梯度、无backward/clip。有效批次只对全部新增参数clip norm1，base始终frozen/eval/no gradient。返回值是已detach的日志标量，不返回未消费的图。

`make_optimizer`只构造新增参数上的AdamW，lr3e-4、wd1e-4，其余保留注册默认值；不step。`train_batch`调用一次上述backward，在有支持时仅有一次实际`optimizer.step()`。before/after hook包围真实调用，供外部持久化attempt/returned计数；空监督不触发hook/step。更新后再核全部新权重、完整AdamW state、step与moments结构和有限性。若更新已经发生而随后检查失败，实际消耗必须保留，不能回滚记账后隐式重试。

纯函数没有文件reader、选模、训练epoch loop、fit授权、恢复入口或重试。它们不是正式runner，未来仍需独立锁定角色、checkpoint、输入、selection/held屏障、早停、制品与发布。新参数49,056/冻结H93,355是当前实现的预期归属，资格脚本将实际重新清点；本文件没有伪造其后继运行结果。

## 独立8步资格：先登记，后运行

资格脚本没有顶层Torch导入或自动执行。其`budget_spec()`仅用stdlib读取九个明确相关source/test文件的字节hash，描述独立预算，不创建预算、不训练。根代理须另行写`report/autonomous_research_20261020/native_curve_information_probe_v1/SYNTHETIC_TRAINING_BUDGET.json`，锁定schema、源码hash和计划，并向CLI提供该精确路径及显式`--expected-budget-sha256`。

脚本拒绝错路径、解析后symlink/junction逃逸、错SHA、缺失/多余schema、不同源码集合/hash或不同预算。验证通过后才以固定私有stage目录的排他mkdir作永久一次性claim；存在即拒绝，失败不删除claim或重开预算。每个真实step之前持久化attempt、返回后持久化completed，并记录实际Python/Torch/CPU线程/FP32环境；不存在自动fit重跑、源数据试训或旧8次额度复用。私有输出仅在本stage的固定`.cache`子目录，公开结果只有匿名计数/hash/布尔检查与上述软件环境。

独立拟计划为：Z/C/F各两次实际step，共6次；F原模型第3步和从磁盘恢复的F第3步各一次，共8次。全部模型为同seed人工初始H及人工前缀/目标，绝不读取既有真实H权重。第一步检查零头导致上游**数据梯度**为零而out梯度非零；第二次backward检查声明模块的上游数据梯度已经打开。Z第一卷积三数值通道的数据梯度为零是预期，支持通道与其余活跃路径仍检查；不能以AdamW weight decay导致的权重变化充当学习证据。

F两步后的真实model/AdamW state先保存到一个仅本次创建的私有磁盘文件，之后才运行原第3步，避免浅引用快照被原地更新污染。恢复副本严格加载model、实际非空AdamW moments/step、CPU Torch RNG及独立shuffle generator；恢复后重新产生人工第3批顺序和随机history扰动，再验证loss、更新后model/AdamW、两条RNG及输出逐位一致。人工扰动只为真实消费RNG，**不是拟加入正式训练的数据增强**。unsupported target NaN只在人工batch的逐位比较中显式允许相等；权重/optimizer状态比较仍严格，不允许NaN等价。

cursor仅绑定固定人工两步后/第三次更新与对应随机批次。这不证明真实epoch、正式dataset iterator或工程中断恢复已验收，也不覆盖未使用的Python/NumPy/CUDA RNG。资格脚本成功或失败都弃用所建合成权重；唯一私有合成checkpoint在测试后精确删除，claim、计数、hash与失败状态保留。不能将资格完成写成H复用、真实训练或模型效果证据。

## 优势、风险与当前状态

优势是将loss/backward与step清楚分离、把唯一实际step置于持久化计数hook之间；八次计划包含真正更新后的梯度与AdamW磁盘恢复，避免用手动非零头或空优化器冒充学习恢复。风险是严格一次性预算下任何错误都会停下，不能无限合成试跑；当前恢复仅人工固定场景，正式输入/源码/身份绑定和训练恢复仍须独立验收。

对当前已测试的loss/shape/冻结边界置信度高；对八步实际优化与恢复结论目前**未验证**；对真实训练收益和研究创新没有本阶段证据。新独立8步预算当前消耗0、真实source调试0、新正式拟合0。后继资格实际计数、参数/冻结/resume统计须由根代理运行后的真实回执给出，不得把预期字段预填为PASS。
