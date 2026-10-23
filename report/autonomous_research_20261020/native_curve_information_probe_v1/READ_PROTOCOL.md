# 完整曲线探针：真实输入与冻结H的有界资格合同

2026-10-23。**本合同仅登记输入与既有选中H复用的资格；不登记正式训练，不产生新风险结果，不恢复任何旧训练预算。** 原数据、旧锁、旧STOP、inner/outer角色封存均保持。新制品仅写入本阶段独立命名空间。

## 固定问题与对象

普通CNN的Z/C/F工程已通过纯合成验收，尚未完成真实来源绑定。此处只问：同一既有C-native前缀在原fold scaler下能否无改变地复原强H输入/anchor、正确提供完整数值与支持，并加载本折本seed的原selected H_STRONG？不以资格过程调网络、选窗口、改标签、挑电池或解释模型收益。

复用原32个source内整域留出fold、576个登记source前缀及64个H_STRONG选中checkpoint（seeds42/3407）。四任务各8折、10个独特来源域；身份和角色不重建。任务名中的outer/inner仅是旧标识，新读取仅限既定source角色；不同任务的重叠及历史开发暴露保留，不能称全新独立测试。

## 阶段一：零数值解码的规划与发布

`plan`只核以下既有身份链与必要文件字节SHA：

- 已完成路由的冻结锁及192＋64未评分屏障，继承其中旧H_STRONG和输入资格绑定；原reference-transfer锁、288单元/416拟合屏障和必要元数据身份不变。
- 旧输入资格的READ_LOCK、INPUTS_READY、INPUT_VERIFICATION、私有READ_MANIFEST/ARTIFACT_MANIFEST/DONE。仅解析元数据，不调用会重新拟合统计、解码额外数组或遍历整套旧制品的广泛验证器。
- 576个精确登记前缀及对应receipt；路径必须解析为原C产品内`private_cells/sha256(uid)/prefix.npz`或`receipt.json`。新清单不继承未来target路径，禁止任意相对路径或越界路径。
- 每fold原source_scaler、derived_scaler及fit/selection/held输入包的字节身份。原fit/selection不含held域，held身份严格匹配预定域；ID仅用于私有管理与配对。
- 64个原source_receipt及execution_receipt，及其登记的selected.pt和validation archive。仅核这些必要旧权重/预测制品，不读last.pt、held_predictions或整套历史工件，不打开source_target。

字节哈希会触及档案整体字节；**0数值解码不等于0数据文件字节读取**。规划不调用np.load成员解码、torch.load或模型forward。公开READ_LOCK只保留代码/协议/身份SHA、角色支持数、域/fold别名和读预算，不公开电池ID、scaler值、权重或私人绝对路径。代码与READ_LOCK实际推送PCSA并核远端SHA、私有发布回执绑定其SHA后，才能执行`qualify`。

## 阶段二：明确成员白名单的真实资格

资格串行、CPU FP32、torch/BLAS每进程一线程，真实训练和optimizer调用均0。exclusive claim阻止自动重跑；若中断/身份或数值失败，保留部分制品、阶段和实际计数，停止该执行，不自动重清洗、重算scaler或绕路替换来源。

1. 从原576个prefix各只解码五字段：`RAW/point_valid/coverage/soh_real/soh_encoded`。RAW为`100×2×3×150` float32，pointmask为`100×2×150` bool。沿用原schema、容量编码与mask处理；不读grid_time、future字段或原pickle。源缓存含其它成员不代表本次解码它们。
2. 在新私有`native_prefixes.npz`保存一次五字段及ID/domain管理数组，并重开七成员确认落盘内容一致。不生成32套重复完整RAW包；原始缓存只读。这是输入制品复用，不是新增测量、模型拟合或全数据清洗。
3. 对32fold只读取原source_scaler JSON及derived_scaler中的`keep`，核fit名单摘要；不重新拟合均值、尺度、常数列或任何派生统计。调用同一原FP32 `apply_source_scaler`，先正确屏蔽无效点，再输出标准化RAW和H。原H模型输入继续按`keep[:100]`遮零；encoded历史和本电池第99索引anchor不遮零、不重新归一化。
4. 96个旧角色输入包各只解码`S/soh_encoded/z100/ids/domains`，不解features400；核每个角色的原顺序、域、历史、anchor及新变换逐值一致。Held仅作前缀输入一致性检查，不读取标签或运行新性能诊断。数值身份不一致不能作为性能差异带入训练。
5. 每fold×seed加载对应已哈希的64个旧selected.pt，验证旧锁、unit、选中epoch、initial/head/state SHA。这里`weights_only=False`会反序列化**完整可信旧checkpoint，包括其中optimizer/RNG对象数据**；不是只解六个参数。仅将六参数和query_positions buffer应用于冻结base，不构造、恢复、应用或step optimizer，不恢复旧随机流。
6. 用本折source-selection H按原32批量重放base query，与对应旧validation archive的`queries`逐值比较。该archive只语义解码queries，共64次；不解prediction、target或mask，不新计算风险。query坐标保持原128点`linspace(100,4999)`。
7. 每fold固定按原fit身份顺序取前2个样本，检验每个seed下Z/C/F的初始融合输出严格等于同一base，且冻结、参数/anchor及相同seed的aux初值一致。共64×3次初始探针调用；此小样本不是可声称完整总体性质的性能证据。
8. 仅对F001、seed42额外保存一次**未训练**probe state并从磁盘重建，比较固定F输入预测一致。共65次checkpoint反序列化：64次原完整checkpoint＋1次新未训练state；不称正式选中模型或optimizer恢复验收。

完整mask始终来自真实前缀，不从零值推断。C只对原有效点求bin均值并回填原有效点；computed feature支持扩张不伪称新增实测。Z保留mask与H重处理；初始零头等价不保证学习后融合安全，全缺失也不自动回退H。

## 完成、保存和未来入口

成功写新INPUTS_READY、私有制品清单、DONE和逐阶段账本，包含实际五字段/旧role成员/query解码与checkpoint计数、32fold/64state身份和精确重放结果；匿名公开只给计数、SHA、fold/unit及性质，不公开受试单位。私有保留完整native输入制品及未训练恢复state，禁止上传。独立执行程序的实际exit0和发布核验由根另记，不能用READY文件代替进程退出证明。

后继输入API必须重新核新READY/清单/文件SHA及精确fold/role，只返回已登记前缀与管理身份，不提供目标入口。真实source标签、训练器、调试优化预算、完整清单、筛选门与新评分屏障须由另一正式执行合同锁定；旧已经打开的评分屏障不授权新候选held评分。

任何资格失败保留准确阶段及消耗，不将未完成写成通过；达到合同范围后不自动加样本、数据或诊断。资格全部通过也仅证明当前来源复用和功能一致性，不证明RAW增量、摘要瓶颈、物理状态、跨域泛化或CCF质量。C仍为运行容量代理、τ为记录偏移，时钟字段存在不等于积分/导数适用性验收。
