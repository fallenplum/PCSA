**候选机制：预测速率条件化的模式初态读取。未预设有效。**

从基点ce58641af359def22391ecc5fe7fab74853ded0d建立独立分支。保持原VIQ前端、局部结构、跨记录Mamba、mean/last到condition路径、原动力学生成器、anchor函数和解析Flow。删除原128→40→16初态映射的5816参数，增加5136参数读取器；两新臂均99845参数，PM16为100525。

H为原64维历史token。key/value均为64→32无bias；16×32学习查询、16×32逐模式读出、16个bias。STATIC的query=e；FLOW的query=e+phi(log(lambda))−phi(log(lambda_init))。omega_l=2^(−l/4)，16个sin加16个cos，幅度固定1。按有效记录masked softmax，得到16个memory，逐模式投影及tanh构造state。无效位置严格屏蔽，全缺失state严格0。

lambda_init来自认证未训练PM16生成器的零速率权重与bias，非训练或评估统计。两新臂同种子全部learned tensors与buffers相同，初次前向相同；梯度路径允许不同。共同PM16初值来自原CPU归档，不从selected微调。隔离CPU RNG tag为pcsa_mode_query_flow_v1_reader。当前附件目录未找到任务书所述的参考三份Python文件；本实现依据冻结公式编写，25项测试是本仓库实际执行的合成检查，不冒称运行了缺失参考包。

主监督保持encoded未来query MSE及anchor MSE，加0.25倍K40/60/80对应独立前向；主/辅交错顺序、有效完整batch分母、AdamW与source点加权MAPE选模不变。16个新fit，每个最多4000成功更新；固定复用Linux PM16与A-Q各8个selected。教师拟合、额外优化调试均0。

新source全部选模、恢复和诊断封存后才统一评价target。唯一主比较STATIC−FLOW；PM16−FLOW、PM16−STATIC、A-Q比较为探索性。固定seed20261106的域内配对电池bootstrap10000次，先同电池平均两种子风险。保留337主电池、288近远共同支持及六窗口，不删风险域。

source诊断预先固定：K40/60/80/100，逐模式速率、相对初值log-rate、delta-query/e范数比、entropy及exp(entropy)有效历史长度（全缺失0）、跨模式余弦/JS、|s|≥0.95饱和率；固定原decoder与anchor的解析局部状态导数，分完整预测/残差/anchor。导数已与自动微分合成核验，不是物理敏感系数。训练首2步和每100步只读现成梯度范数，无额外优化。

QUERY_REF及QUERY_ROLL1只改变reader收到的速率；H/c及真实Flow的lambda/mu固定，state与anchor正常重算。保存原/干预预测、anchor、attention、state和逐电池差异。source固定首个最多8块小批次把reader速率作为叶节点，其余H/c/直接Flow参数detach，求预测平方均值梯度。该标量依赖性不解释成因果贡献比例。

部署仅raw、point_mask、cutoff与已知query，不输入SOH、未来长度/支持、元数据或teacher。数据仍是既有provided-record加工合同，phase mask的静态容量阈值限制保留。新分支不能抹去四域历史曝光。
