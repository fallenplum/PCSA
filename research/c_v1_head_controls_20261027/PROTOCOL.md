# C-v1 冻结 SOH Transformer：普通预测 Head 匹配对照

登记日期：2026-10-27。阶段：`c_v1_head_controls_20261027`。沿用分支 `codex/query-objective-head-audit-20261027`，不修改已经冻结并完成的 Oracle 阶段。

## 1. 问题与证据边界

前一阶段表明固定128节点的离线标签投影误差小于实际预测误差，并发现训练监督随记录距离收缩。这不足以定位原 Head 为失败原因。本轮只问：**给定同一已选中、冻结的历史 Encoder 表示，普通读出结构的改变是否带来可复核的 source-validation 差异？** 三种 Head 是归因控制，不作为新颖网络或已达 CCF 水平的主张。

本轮不重复 BS_MLP 的 MSE/L1 试验，不训练 Encoder，不使用 Oracle 系数或未来标签构造历史表示，也不将 Oracle 当预测能力。换用历史上已训练的 SOH Transformer Encoder 是本轮明确的新条件，不能把与 BS_MLP 的差异称为纯 Head 效应。

保留 C-v1 容量比例代理、原四任务、数据/标签/mask/scaler、前100条历史及本电池记录99 anchor。其目标仍为 `max discharge-Ah / (prefix-static nominal-Ah × DoD)`，encoded=(ratio-.8)/.2；非认证 RPT SOH。τ是记录偏移，不称已核实的物理循环距离。只访问 source-train/source-validation；任务名中的 outer/inner 不是访问这些数据的授权。

## 2. 固定 Encoder、输入与缓存资格

旧来源为 source 锁 `488bb6e304fe26d88ffda3ada9aa828f3848f80f78e279c9084f064d9bcb2a54` 所绑定的八个 `SOH_TRANSFORMER` selected checkpoint：四任务×种子42/3407。其旧结构为标准化 SOH100 → Linear(1,64) + 固定位置编码 → 两层 TransformerEncoderLayer（4 heads、FF256、dropout .1），原输出为 token 均值 → Linear(64,128) + z100。

仅在资格通过后使用冻结历史 token `H[B,100,64]`。提取严格为：

`H = input_projection(S[:,:,None]) + position_encoding[None]`，然后依原次序通过两层 `layers`。

全部原参数 `requires_grad=False`，完整旧模型及每个子模块保持 `eval()`，用 `no_grad`、CPU FP32、batch32、torch threads1。没有新的 pooling、归一化、位置编码、token 选择或 masked-history 改动。模型 forward 不接 future target、future mask、domain、ID、真实寿命或未来长度。新的 Head 只接这些前缀 token、本电池 anchor 和事先固定的 query 坐标。

资格前先生成并公开发布代码与只含元数据/哈希的输入锁；`plan_inputs` 本身不解码数组或权重。精确锁定以下32个数值/辅助来源：

- 8个旧 `SOH_TRANSFORMER selected.pt`，只在已发布授权的资格阶段完整反序列化。该格式会同时解码嵌入的 optimizer/RNG 对象；**仅应用 model_state，不应用或恢复 optimizer/RNG**，不能宣称完全未读旧训练状态。
- 8个对应旧 source-validation 保存包，资格只显式解码 `queries`、`ids`、`query_positions` 三键，用于旧 Head 输出重放；不解码该包的 target/prediction/mask 或其它字段。
- 四任务各 `train.npz`、`val.npz`、`scaler.json`、`manifest.json`。source NPZ只显式解码 `S,soh_encoded,z100,target,mask,ids,domains` 七键，不解码 RAW 或其它成员；scaler/manifest只读且按旧锁核身份。

实际 source 根由私有配置指向既有 `_hcld_observation_dynamics_worktree/dataset/hcld_causal_v1`；旧权重与凭据来自 `_n36_mechanism_attribution_worktree`。公开锁保存相对角色和 SHA，不保存私人绝对路径。旧 source 锁、完成凭据、八个 receipt、旧源码、本轮所有实现/测试及协议均绑定哈希。任何路径、角色或哈希不符就停止，不回到 RAW 重建或修数据。

资格必须对八个 selected 模型全部完成：核 checkpoint 自身 state SHA、task/seed/epoch/source/scaler 身份；保持完整参数不变；提取 train/val H；由原 Head 对 val H 分 batch32 单独生成 query，与既有 query 包逐值比较。优先记录 exact equality；唯一预先允许的浮点边界为绝对差≤1e-6、相对容差0。不得失败后改容差、调整后端或反复重放救援。每个模型只登记一次资格尝试，失败保留实际消费并停止。

私有缓存为每个 task/seed 的 train/val 两包，纯数组字段为：`H(float32[B,100,64])`、`z100(float32[B])`、`target(float32[B,5000])`、`original_mask(bool[B,5000])`、`ids/domains(原字符串[B])`、`soh_encoded(float32[B,100])`、`query_positions(float32[128])`。缓存不改变标签或 mask。H 的模型计算只消费 S；标签/mask/身份在监督和评分部分隔离使用。

每组缓存独立绑定 selected 文件 SHA、完整旧 model_state SHA、仅 Encoder 的 state SHA、source/scaler SHA、缓存 SHA、原 Head 重放差异及资格输入锁 SHA。八组全部 PASS 后才能冻结正式24单元锁；不能用部分通过组先训练或删任务。正式 worker 只在消耗该单元授权后读取对应两个已核缓存，不重新解码原 checkpoint 或原 source 数据。

资格消费另记：selected checkpoint 解码次数、source NPZ/原query包解码次数及字段、Encoder前向批次数与处理样本数、原 Head 重放前向批次数、状态前后 SHA。此阶段真实 forward 不为0；新增训练 fit、backward、optimizer step均为0。正式训练的缓存读取与24次Head训练消费另计，不能混进资格账或隐藏成无计算。

## 3. 三组 Head 与正式预算

|组别|固定比较定义|
|---|---|
|`POOL_NODES`|相同 H 先均值池化，普通多输出 Head 一次产生原128节点残差|
|`TOKEN_QUERY`|同一固定预测坐标从相同100个 H token 条件读取，再产生对应节点残差|
|`POOL_FUNCTION`|相同 H 均值状态与固定预测坐标进入共享函数，逐点产生原128节点残差|

三者均加 z100 一次，保留原线性插值及原128点监督。只检验“池化多输出、按 token 条件读取、池化共享函数”这三个普通读出，不能同时变更 Encoder、输入信息、query数、损失、标签或 scaler。预测坐标固定表示已知记录位置，不按真实寿命或未来有效长度归一化。

逐层实现、参数数量、活跃参数及各 task/seed 初始状态 SHA 在正式锁中核实。当前参数匹配目标约为24832/24815/24821；以实际冻结实现为准，不能用不参与计算的参数补数。不同结构即使用同种子初始化，也不能宣称全部参数逐值相同；同 task/seed 的三组必须复用同一个 Encoder 缓存及相同数据顺序，记录各自初始化与共同模块的实际对应关系。

|任务|seed|三组|
|---|---|---|
|outer_HUST / inner_ISU_ILCC|42、3407|全部三组|
|outer_ISU_ILCC / inner_MATR|42、3407|全部三组|
|outer_RWTH / inner_Stanford_2|42、3407|全部三组|
|outer_MATR / inner_Tongji|42、3407|全部三组|

正式预算固定 **24次 Head source fits**，不重训旧 Encoder 或 MSE/L1，也不添加第四个 Head、联合微调、额外seed、超参数搜索或救援fit。原八个 Encoder及其原 Head 的历史训练是额外既有预训练消费，报告其实际epochs/updates，不能将本轮说成与从头训练 BS_MLP等总预算。相同 seed 同时决定已有 Encoder 和新 Head，跨种子变化包含两者，不能只解释为 Head 随机性。

## 4. 优化、监督与选模

统一 CPU FP32、torch/BLAS threads1、num_workers0；AdamW lr3e-4、weight_decay1e-4、batch32、max40epochs、patience10、gradient clip norm1。每个同 task/seed 的 Head 从独立显式相同 seed 初始化，shuffle 使用同 seed 的独立 torch Generator；实际共有 epoch 的顺序 SHA逐条核验。只优化 Head 参数，H无梯度，Encoder不在 optimizer 内。

仍为原128个标签索引 `rint(linspace(100,4999,128,dtype=float64))`，推理网格为原保存float32位置；不修正两者舍入差。训练 loss 为有效 query 点上 encoded MSE，分母为该 batch 有效标签点数。缺失点先安全屏蔽；全缺失 batch不更新且登记，不把缺失 target 当零标签。没有 dense损失、等域训练损失、起点约束、单调、时段加权或附加正则。

每epoch只按 source-validation 完整未来、等电池/等域 native MAE 严格下降选 checkpoint，平局保留较早epoch；距上次最佳epoch达到10则停止，最多40epoch。checkpoint保存Head模型/optimizer/RNG、选中epoch、完整history、哈希和数据顺序；选中后独立恢复与复算，并私有保存query/dense预测、target和mask。不能按最终某个domain或其它指标重选。

按锁列执行并保留失败、不完整及未启动计数；source选择规则不等于禁止epoch验证，但不根据这些结果修改其它单元。每个正式单元完成后保存并推送适合共享的回执与聚合；原数据、标签、ID、权重与完整缓存仅本地。发布失败保留现场，不换仓库路径规避，不自动重训。

## 5. 评分、归因与停止

评分支持不变：原 original_mask 且 native target>.01 且数组索引≥100。保持原插值、完整未来 MAE主指标、逐电池RMSE、MAPE、各domain/seed、逐电池改善比例、原全部窗口与τ50/100/200/400、水平/残余/交叉项和负预测描述。MAE/RMSE/bias使用容量比例单位，MSE及分量为其平方，MAPE为百分比。

主配对在同 task/seed/ID/支持上比较三个Head，先电池、再domain等权、再seed与task等权，保留所有反例。原Encoder+原Head重放仅为资格与历史参照，不把未重新训练的旧Head当等参数的新训练对照。不能因某Head相对旧端到端Transformer更好或更差，就归因为“冻结成功/失败”。

source-validation既用于历史Encoder选模，又用于本轮Head选择，并已多次用于开发；本轮不是独立泛化证明。四任务训练/验证电池有重叠，种子不是独立电池，不新增把重复出现当独立样本的显著性或CI。本轮不访问inner/outer，也不复用其排名来决定Head。

优势是固定给定表示和信息范围，能直接比较常见读出的必要性；风险是冻结Encoder可能限制各Head，旧Encoder与本轮反复使用source-validation选择、样本有限、时间支持不均和容量代理仍存在。若效果混合，结论保留为读出/任务依赖；即便某Head稳定改善，也只能支持该冻结表示与预算内的预测价值，不能直接称新颖机制、Head是唯一瓶颈或物理退化已被识别。

完成24次或发生按合同必须停止的失败后交付中文报告与完整消费/身份账，区分实际完成、失败、未启动。**不自动追加联合微调、三者组合、Mamba、RAW、HCR、outer或下一轮训练。** 本阶段科学目标为普通Head归因控制，不以增加模型复杂度代替研究创新论证。
