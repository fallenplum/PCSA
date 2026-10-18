# HCLD B_BMF：完整 BatteryMFormer 同信息适配审计

## 当前结论

**完整结构已实现并通过 15 项 CPU 合成测试；真实数据 P0 和 P1 尚未在此审计中执行。** 其中默认完整尺寸已做预测、合法辅助目标与反向传播，所有 `requires_grad=True` 参数均获得有限梯度。这证明接口可执行，不证明真实数据合法性、可学习性或预测收益。

没有采用 M8 的简化替代器；没有运行官方每 epoch 使用 test 的训练入口；没有打开 source/inner/outer 数据、下载大权重或改动全局环境。

## 来源及完整性的含义

官方来源固定为 [BatteryMFormer `febe174032ad4861fa057b9af23f5bcee8a8fb77`](https://github.com/Ruifeng-Tan/BatteryMFormer/tree/febe174032ad4861fa057b9af23f5bcee8a8fb77)。本轮在线实读其仓库声明及 [固定模型源码](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/BatteryMFormer.py)。该仓库明确使用 BatteryLife v11 和预计算 aging-condition embeddings；这些额外条件不在本轮严格信息表中。

实际调用父提交既有 `baselines/BatteryMFormer/`，不新增复制第三方代码。父版本 `report/n44_bmf_core/CODE_EQUIVALENCE.json` 已记录 vendor attention/decoder 与官方固定版本一致，以及移除惰性诊断赋值和关闭 trajectory-only guard 后模型 AST 等价。本轮重新记录这些本地文件 SHA；历史等价结论与本轮验证各自标记，不伪装本轮重新执行了全部历史审计。原模型有一个关闭的 trajectory-only guard；本适配不调用该 shortcut。

| 官方部件 | 本适配 |
|---|---|
| temporal/intra-cycle RAW view：flatten、linear、两层 residual MLP | 保留 |
| SOC-local view：kernel10/stride10 patch conv、LayerNorm、跨100记录 MLP | 保留；第四通道及缺失 mask 作下表所列同信息适配 |
| condition-aware query 和 attention | 保留；condition 输入固定 zero1024，偏置可学习人口常量 |
| 八个 query、四层 decoder、8 heads、d128 | 保留 |
| 64 memory slots × 512、top2 cosine retrieval、gate fusion | 保留；随机初始化，无真实目标原型初始化 |
| future trajectory encoder、recovery decoder、memory alignment | 保留；训练目标由 forward 外部计算 |
| EOL/life head | 模块保留以追踪来源，冻结且 loss=0；本任务没有合法对应 EOL 标签 |
| 原 future output length | 改为128，和 P1 固定 query loss/全部模型的预测节点一致 |

这里的“完整”指保留双视图、decoder、memory、gate 及所有合法辅助学习路径。**不是使用原论文全部 metadata 或原训练数据/输出协议的原生复现。** 不将本轮结果直接与论文数字混排。

## 同信息输入及明确改变

公开推理接口只有 `forward(S,z100,RAW,observed)`，返回 `[B,128]`；`forward_branches` 相同四个参数，仅返回预测与审计用 memory/gate/合法有效性。没有真实未来、未来 mask、EOL、总长度、电池或域 ID、材料、温度和文本输入。

| 输入/操作 | 来源与适配边界 |
|---|---|
| S `[B,100]` | C 数据版、source-train 统计标准化的 encoded SOH；本模块不拟合统计 |
| z100 `[B]` | 未经 source 标准化的 encoded SOH100，只在最终残差后加一次 |
| RAW `[B,100,2,3,150]` | 同一 C 版、相同前缀/VIQ/source scaler；无每样本未来归一化 |
| observed | 与 RAW 同形状的 Boolean 观测 mask；先 `where` 清理无效值再运算，观察到的 NaN 则报错 |
| 第四曲线通道 | 两个 phase 各自固定0→1的150点位置；**只是已知位置，不称实测 SOC，也没有新电化学坐标信息**。原生 SOC 条件被确定性观测位置替代 |
| 三个 manual features | `[S_k, S_k−S_(k−1), (k−1)/99]`，第一条差分0；全部由同一 SOH 历史及固定记录坐标确定，不使用原生额外人工工况特征 |
| RAW拼接 | phase各150点，合并为300；patch10恰好整除150，任何 patch 都不跨 phase 边界 |
| 缺失 patch | native cycle mask细化为 point-derived、per-cycle/per-patch hard mask；全空 patch 排除 decoder attention，防止 MLP bias 伪装内容 |
| 全 RAW 空 | native temporal tokens 仍含真实 S；因此有限且仅依赖 S/固定位置/学习人口信息。**不新增 B_S 旁路、不宣称与独立 B_S 权重的预测逐位相等** |

完整输入下，适配器的双视图、decoder、memory、gate 与本地官方 Model 推理路径预测逐位相同；这个测试使用相同合法派生输入、同一权重和 dropout=0。缺失输入下的精细 hard mask 是明示适配，不假称原代码原样支持逐点缺失。

## 辅助监督、优化与计数

`auxiliary_loss_terms(branches,target128,target_mask128)` 在预测 forward 之外调用，返回：

- `recovery_sum`、`recovery_count`、`recovery_weight=100`；
- `alignment_sum`、`alignment_count`、`alignment_weight=10`。

未来编码器只编码真实 source-train target，缺失 target 在进入编码器前置0；重建仅在合法 query 上评分，alignment 仅计至少一个合法 query 的电池。缺失模式可能影响训练用目标嵌入，这是部分轨迹监督适配的限制；未来编码器和 mask 均不进入预测路径，也不在推理时检索真实标签。target 无效 NaN 不会先做乘法。本模型不对未来内容做额外外推/伪造补全。

微批积累必须分别对 recovery 的有效 query 数和 alignment 的有效电池数使用整个 effective batch 的分母；不能平均各微批均值。便利方法 `auxiliary_loss` 只供未分割 batch/单元测试，不替代主训练器归约。主预测 loss 保持 P1 encoded query masked MSE。

初始建议显式登记原既有完整基线配置 AdamW lr=1.5e−4、weight_decay=0，recovery100/alignment10/life0；它是文献基线原生优化路径，不能冒充 HCLD 公共3e−4 的严格单模块对照。effective batch32、最多300、min80、patience40和 source-only checkpoint 按本轮协议执行，任何 source-only LR 扩展单列训练次数。此审计没有运行 optimizer step，也没有选择超参。

实测默认配置：总参数 **2,712,434**；可训练参数 **2,580,849**。冻结131,585包含 zero-condition 权重131,072和非法 life head513。condition bias仍可学；不使用闲置权重冒充活跃容量。future encoder/recovery 参与训练、部署不需要，其部署成本由总实验 profile 另外实测。

## 本轮验证

`D:\Anaconda\envs\tslib\python.exe -m pytest -q tests/test_hcld_bmf.py --disable-warnings --maxfail=1 --junitxml=report/hcld_v1/BMF_SYNTHETIC_TESTS.xml`

结果：**15 passed in 8.30s**。覆盖推理签名、默认完整模块尺寸、完整尺寸 backward、完整观测与官方预测逐位一致、anchor一次、phase边界、无效NaN不变性、全部RAW缺失有限、未来辅助标签不改变预测、辅助mask/空电池、微批sum/count、两视图/decoder/memory/gate/目标编码器梯度，以及非法输入fail-closed。合成缩小配置仅用于部分针对性数值测试；完整默认配置另有独立 backward 测试，没有将小模型成绩冒充完整尺寸测试。

15项测试不是原论文原模型自带测试，也不是56单元实验完成。source-only八电池 debug fit、真实 C cohort 合同、GPU MAC/耗时/显存和恢复更新计数仍由整轮 P0 负责；这里未读取任何真实 cohort。

## 优势、风险及证据等级

优势：保留最近文献基线核心预测/辅助结构；所有实际预测输入与 HCLD 同预算；future supervision移出forward后可审计，并提供精确微批归约接口。实现正确性的当前置信度为高：来自合成测试、默认完整反向传播及完整输入 native 数值等价。

风险：固定 phase 内位置不是认证 SOC，zero-condition不是原论文额外工况；三项派生 manual features、128节点目标、部分轨迹零填充均改变原生任务路径。真实 source 可学习性、跨域收益和 native推荐学习率适合性仍未知，置信度不评级为已验证。若P0发现无法下降，应先依据单位/索引/梯度及原生 LR 检查，不用欠训分数否定论文或整个 RAW 方向。最终性能比较需明确“同信息任务适配”，全部负结果及调参次数保留。
