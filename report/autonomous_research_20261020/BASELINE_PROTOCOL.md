# C-v1 容量历史与直接函数基线资格试验

事前版本：2026-10-20。所属阶段是自主研究的基准资格建立，不是新颖模型或投稿结果。既有 HCLD 和旧 L 的结论不回写。

## 数据与范围

只复用 `HCLD_C_V1` 别名下原四任务的 train/val NPZ、manifest、scaler 与 provenance。原 source-train/source-validation 队列、C 目标、mask、前100记录、固定查询坐标完全不变；不重新清洗、修复、插值标签、调整阈值或删除域。

任务为 outer_HUST/inner_ISU_ILCC、outer_ISU_ILCC/inner_MATR、outer_RWTH/inner_Stanford_2、outer_MATR/inner_Tongji。outer/inner 字样仅是现有划分的标识；本阶段只读取这四项对应的 source train/val，不打开 inner、outer 数值数据。source-validation 曾被用于开发，不称独立验证或 OOF。

目标是提供记录的 max discharge-Ah / (prefix-static nominal-Ah × DoD)，不是已认证的 RPT SOH 或 EOL。沿用原 encoded 坐标 `(capacity_ratio−.8)/.2`；prefix/scaler 依赖只来自既有已核验 C 合同。仪器级上游认证仍未成立，mask 只表示该合同的有效支持。

未来操作工况不作为已知输入。此处点预测面向已有观测分布中的未来记录容量，不能解释成给定任意未来协议的物理轨迹或干预效果，也不承诺唯一确定未观察到的膝点。

模型只接收同一100维 `S` 和本电池 `z100`；数据集域、身份、未来长度/mask/标签不进入 forward。不读取 RAW 数组。Ridge/OLS 可用同信息等价的已编码容量历史。prefix 均由原合同要求完整有效，不对结果重选样本。

预测坐标为128个固定记录位置 `linspace(100,4999,128)`，训练监督取原四舍五入查询索引，完整评分按原查询插值。anchor 是同一电池已观察记录99的 encoded 容量，只加一次。所有 τ 是 `99+τ` 的记录索引，不称连续物理循环；真实循环号/时间未在本轮新增为模型输入。

## 完整预算

|类别|定义|最大执行量|
|---|---|---:|
|神经训练|BS_MLP、SOH_TCN、SOH_TRANSFORMER、FITS_CORE × 四任务 × 种子42/3407|32次正式 source fits|
|闭式训练|masked Ridge，固定 alpha=`1e-4,1e-2,1,100,1e4` × 四任务|20次闭式 predictor fits|
|无全局训练预测|ANCHOR_HOLD、ANCHORED_OLS × 四任务|8次 source-validation 预测单元|
|真实数据调试优化|禁止|0次更新|
|人工验收优化|仅 forward/backward/恢复校验，不调用 optimizer.step|0次更新|
|inner/outer 评分|本阶段禁止|0|

20次 Ridge 拟合是公开登记的固定超参数比较，不隐瞒为“一个无训练基线”。每项 predictor 含128个按有效监督拟合的查询输出，不把单输出求解藏成额外候选搜索；原始每 alpha 结果全部保留。OLS 每电池前缀的局部斜率估计属于该预测算法，报告估计数量，不称没有计算。

Ridge 按任务 source-validation 等域 MAE 选一个 alpha，按登记 alpha 升序执行，只有严格更低的 MAE 才替换；完全平局保留较小 alpha。不使用 inner、MAPE 或域别另选。Ridge 与两种无全局训练预测各只有一份确定性结果；对两个神经种子的比较可复用同一确定性预测，但不能将其算作两个独立种子或独立电池证据。

不自动增加种子、alpha、模型、训练轮数或失败后重训。不复用旧 MAPE 选中的 checkpoint 作为新 MAE 规则下的最优对照。

## 模型定义与对照目的

- **BS_MLP**：原 HCLD B_S 的100→128、GELU、Dropout(.1)、128查询输出，再加 z100。它是熟悉的直接参考，重训于本阶段统一选模规则。
- **SOH_TCN**：token宽64，三个局部残差块，各两个 kernel3 卷积、dilation1/2/4、GELU、Dropout(.1)，平均池化与直接128输出加 anchor。检验更强的局部容量历史函数类。
- **SOH_TRANSFORMER**：宽64、固定正弦位置、两层四头、FF256、Dropout(.1)、平均池化与直接128输出加 anchor。提供全局容量历史参考。
- **FITS_CORE**：ICLR2024 FITS 核心式频域线性参考。只由前100个 S 计算实例均值/方差，rFFT保留前8频率，复线性映射8→400；固定总长度5000、倍率50，补零到2501频率并 irFFT，乘倍率、还原实例尺度。固定 query 处的预测用 `z100+(predicted_S−S_last)*source_soh_std/.2` 变回 encoded 输出，该式只实施坐标转换，不设新的 h=0 约束。不存在未来长度归一化。K=8事前固定，不搜索。
- **Ridge**：相同 S100 加未惩罚 intercept，分别拟合 query 的 encoded target−z100。目标为平均有效 MSE + alpha×权重平方和；每个 query 只用其有效 source-train 监督。无任何训练支持的 query 设零残差、回退 anchor，公开支持数，不用 validation 的标签补训练头。
- **ANCHOR_HOLD**：所有未来查询等于本电池 z100。
- **ANCHORED_OLS**：前100个 encoded 容量对记录0..99做含自由截距的 OLS，取其斜率；未来输出 `z100+slope*(q−99)`，不使用拟合截距、不挑窗口、不裁剪负预测。

模型容量不同，实际参数、活跃路径与开销如实记录；这是强基线比较，不能据其排名宣称某一算子的纯因果贡献。未来创新消融另需同输入/参数匹配。

FITS 只迁移核心数学计算，不搬入官方每epoch测试集监控；也不使用其默认 backcast+future loss。本轮所有神经模型统一仅 future128监督。结果称 FITS-core adaptation，不能冒称原论文协议复现。官方来源：[论文](https://proceedings.iclr.cc/paper_files/paper/2024/file/701251e1db4a2e4dd2ef23f5265d5936-Paper-Conference.pdf)、[模型](https://github.com/VEWOXIC/FITS/blob/main/models/FITS.py)。

## 优化、选模和评分

统一 CPU FP32、threads1、串行执行，避免占用现存 GPU 工作，也避免 complex FFT 与 fp16/GradScaler 不兼容。AdamW lr3e-4、weight_decay1e-4、batch32、max40epochs、patience10、clip1、workers0；同种子数据顺序相同。仅128-query masked encoded MSE训练，有效监督分母显式计算，空监督 batch 不执行更新并记录，不伪造零标签。loss/输入无 NaN 才执行反向。每项 source-validation **等电池、等域真实容量比例 MAE 严格改善**选 checkpoint，保留最后完整状态及独立 checkpoint 重放。

评价主指标为原支持上的真实容量比例 MAE；RMSE、MAPE 全部必报，支持统一为旧 mask 且还原实值 >.01、prefix0:100排除。MAE 作为新估计目标及选模规则在训练前登记，因为相对分母可能放大低容量代理点；不据结果调阈值，不声称它消除了代理语义风险。跨任务先任务内等域，再四任务/种子等权；不把重复任务/种子当独立电池。

保留全部域、种子、支持数、原 τ50/100/200/400、近端[100,150)及原窗口、逐电池指标和预测可用性。全未来每电池每种子 e=真实比例误差、b=mean(e)、r=e−b，MSE=b²+mean(r²)；窗口保留交叉项。全未来 b 使用未来标签，只是离线分解，不能作为部署校准。预测负容量比例仅作质量描述，不拟合路由或阈值。

## 顺序、锁和下一步决策

先提交协议、代码和人工验收，再生成执行锁：source/scaler/provenance 哈希、四任务、32/20/8完整清单、每task/模型/种子初值哈希、优化与选模常量。scaler 数值、数据身份/数组仅留私有；公开锁只含哈希与别名。锁生成后不按 source-validation 结果改剩余任务。

每个完整训练/闭式/无训练预测单元保存并推送适宜共享的结果；正式神经权重、优化器/RNG、训练历史、attempt ledger、完整逐电池预测/标签/mask 仅本地。失败保持实际消耗与状态并停止，不无限救援；推送故障不改变目标仓库。

完成全部预定 source 单元并独立复算后才决定下一立项。本阶段不预设某个基线必须输，也不将一次最优均值称统计显著。它只建立 C 合同下容量历史函数的下限与误差形状，不能跨标签、指标和选模规则去解释旧 L 的参考收益，也不能据此否定 RAW 条件增量。后续必须在同 C 输入/监督/选模合同下比较 RAW，才能检验新增信息。下一候选仍须说明可观测信息怎样支持未来预测，并以主要创新的消融来验证。资格赛本身不构成新颖方法或 CCF B/A 达标证明。
