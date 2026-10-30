# PCSA：严格 VIQ 四域 LODO 的 Mamba–Flow 优势确认 V1

日期：2026-10-30。建议执行基点：`fallenplum/PCSA@73526e1a2e61368f148e63697e28257a56600e19`。
建议独立分支：`codex/mamba-flow-fair-confirmation-v1`。

## 0. 本任务的目的和授权边界

确认当前普通层级 Mamba＋pooled Flow 的四域平均优势，在起点监督的相对权重一致、优化更新预算不再明显悬殊后，是否仍然成立。

这是一轮端到端方法的受控确认，不是新机制实验，不是证明 Mamba 骨干具有普遍优越性。不同方法保留自己的预测头及已登记的训练期辅助目标，因而即使胜负成立，也不能将全部差异归因于注意力与 SSM。

保持严格 VIQ 信息预算、四个原 LODO、原目标数值和合法容量支持。不恢复 SOH100 输入，不用倍率/温度/材料/来源 ID，不改测试名单，不重新清洗全库，不训练 EPO/QSR/Carry，不增加签名阶数、谱或门控。

最多新增 **12 个训练轨迹**：3 方法 × 4 目标域 × seed42。不能因单域结果增加 seed、追加训练上限或切换方法。连续完成输入等价检查、12个训练、源端选择封存、统一目标评分及结论，不停在“已经准备好”。本任务是建议的后续计划，未在本对话环境执行。

## 1. 已有结果与本次需要消除的混杂

上一轮已完成8个适配基线，数据与部署信息相同。目标四域等权结果：

| 方法 | MAPE% | native MAE |
|---|---:|---:|
| B0：普通层级 Mamba＋Flow | 9.864475 | 0.091650 |
| B1：路径 token＋普通 Mamba＋Flow | 9.420602 | 0.088541 |
| CPTransformer-VIQ | 13.590759 | 0.123364 |
| BatteryMFormer-VIQ | 11.720566 | 0.107252 |

保留的反例：CP/BMF在ISU_ILCC和MATR优于B0/B1，在HUST和RWTH显著恶化。不能只依据四域均值宣称每个来源均胜出，也不能按目标成绩为每个域挑不同模型。

本次针对两项已知差异：

1. CP有效batch512，而每折训练电池仅392–480，因此每epoch只有1次更新；各折250次更新到限，best epoch为248/249/242/249。旧B0训练更新为2490/2550/2327/3276。不同方法允许不同优化配置，但到限结果不能声称充分收敛，更不是单骨干归因。
2. 新基线主future为encoded MSE，起点却为native MSE；native=0.8+0.2×encoded，使起点项相对future只有旧B0的0.04倍。本次统一的是相对损失权重，不把原结果偷偷替换成新结果。

其他差异仍保留并披露：原CP/BMF Direct Head，B0的共享Flow；BMF原source-only recovery/alignment；参数数、学习率与dropout；初始化和优化轨迹。这些不在本轮伪装成相同。

## 2. 固定模型矩阵：只使用已有方法

| 新模型名 | 从哪里复用 | 目标域 | seed |
|---|---|---|---|
| B0-FAIR | `scripts/signal_only_4lodo_epo/model.py` 的B0 | HUST/RWTH/ISU_ILCC/MATR | 42 |
| CPTransformer-VIQ-FAIR | `scripts/viq4lodo_baselines_attribution/adapters.py` | 同上 | 42 |
| BatteryMFormer-VIQ-FAIR | 同上 | 同上 | 42 |

B1只列历史描述，不因其目标均值最低而晋升为主模型。本轮选择B0是因为它是预设普通Mamba对照，且旧source-validation四context总体优于两个新增适配。

三种方法全部重新从各自原seed42初始化训练，不能只给一类延长预算、另一类继续使用不等价旧选中权重。初始化哈希、数据loader顺序、优化器状态和更新计数均存档。

## 3. 数据与评价合同：逐字节复用，不新增研究变量

复用上一轮四fold身份、未标准化记录局部VIQ缓存、各fold source-train scaler、原标签、合法容量状态及固定128query。

| 目标域 | train | validation | target |
|---|---:|---:|---:|
| HUST | 480 | 52 | 44 |
| RWTH | 477 | 51 | 48 |
| ISU_ILCC | 392 | 42 | 142 |
| MATR | 427 | 46 | 103 |

K100含义仍为最早100条provided records；不改称100个已认证物理循环。网络不使用额外元数据，上游相位mask继承静态容量阈值这一限制仍保留。

未来query：`round(linspace(101,5000,128))`。原合法未来mask和起点辅助mask不变。目标长度/EOL不能进入推理。CP/BMF仍保留完整原Direct头，训练只用已登记query；主评价仍按固定query线性插值重建，不能混入未主监督输出行。

source-validation仍用旧登记K100全未来点加权native MAPE选checkpoint。主表继续逐电池宏MAPE再四目标域等权，同时报告native MAE、逐电池RMSE宏均值。不因此次检查看到source/target差异修改选模统计量。

## 4. 统一目标尺度：这是必须实现的修正

设 `encoded=(native-0.8)/0.2`。

公共损失统一定义为：

```
L_public = mean_valid_future_query((pred_encoded - target_encoded)^2)
         + mean_valid_anchor((anchor_encoded - anchor_target_encoded)^2)
```

future与anchor分别按本有效batch的合法支持数归一，权重均为1。anchor无合法支持时该项为零，但不删除电池。

B0原输出native，在损失接口转换成encoded。CP/BMF原输出encoded，直接使用。评估一律转回native。禁止转换两次。

等价native表达是 `25*(MSE_future_native + MSE_anchor_native)`，但为避免改变优化数值尺度，实际使用上面的encoded实现。

这里的统一不意味着所有参数梯度相同：Flow起点实际加在未来输出上；Direct第100条输出是独立行。本轮不修改这一结构，须在解释中保留。

BatteryMFormer保留原登记source-train的100×recovery、10×alignment；不把它们加给其他模型，也不删去以追求一个貌似完全相同的损失。逐项记录未加权、加权损失和其归一化分母。它们仍是方法固有训练差异，不进入验证/目标预测。

合成测试须覆盖：native误差0.02对应encoded误差0.1；未来与起点两项转换一致；有效batch的微批累积等价；非法标签NaN被mask后不污染梯度；预测n=100与模型接口约定一致。

## 5. 固定优化预算，不再用相同epoch假装相同训练量

所有方法共同：
- 有效batch32；小于32的尾batch使用真实样本数；每轮shuffle，不重复一个电池填满batch。
- 微批按显存选择并累积，不改变有效batch及损失分母。
- 最多4000次**成功**optimizer update。
- 每100次成功更新做一次完整source-validation。
- 至少1500次成功更新后才允许早停；随后10次连续验证无改善则停。
- 初始状态可做数值诊断，不纳入best checkpoint候选；选择从第一次100-update验证开始。
- 最佳验证差小于或等于1e-12按并列处理，保留更早checkpoint。
- 不使用target结果决定早停、调整学习率或增加上限。

保留方法各自原超参数，不新增搜索：

| 项目 | B0-FAIR | CP-VIQ-FAIR | BMF-VIQ-FAIR |
|---|---:|---:|---:|
| learning rate | 3e-4 | 5e-5 | 1.5e-4 |
| AdamW weight decay | .01 | .01 | 0 |
| dropout | 原B0配置 | 原CP .2 | 原BMF .1 |
| scheduler | 无 | 无 | 无 |
| gradient clipping | 原B0=1 | 原adapter实际无clip | 原adapter实际无clip |

以上保持原差异是为了有限确认，不代表这些配置是每个模型的最优。统一batch/update上限也不是唯一公平性定义。记录sample presentations、耗时、显存、梯度有限性及成功更新，不能把同updates说成同FLOPs或同收敛度。

总体上限48000次成功更新；AMP溢出尝试单独记录。非有限损失或工程恢复不得用来生成新seed或改变候选。新增真实数据debug训练为0；先做合成测试再运行真实矩阵。

若best checkpoint靠近上限，报告预算约束，不自动续训。若有真正阻塞，记录错误、保留旧结果并继续其余单元；不伪造完成。

## 6. 不改变预测头，不重启EPO

原Direct头未使用的独立输出行不参与主评分，因此不能说旧结果是“评分了随机输出”。但Direct的逐query参数和Flow跨时间共享参数是实际不同归纳偏置，必须保留这个解释边界。

不得在本轮压缩CP头、给CP/BMF换Flow、给Mamba加metadata、调整Mamba宽度或深度、放大EPO生成元。普通Flow的优势不证明已关闭的EPO算子有效。

若后续需要骨干因果归因，再另立同前端/同输出头/近似同容量的2×2模型实验；不在本次12fit中临时添加。

## 7. 保存与访问规则

- 新LOCK、最终resolved config、代码SHA和input/mask/query哈希在训练前冻结。
- 每次验证保留source逐电池query预测、native风险、损失分项和update/sample计数；保存best与resume完整checkpoint及RNG。
- 12个source选择全部完成并封存后统一进行target评价；不在每完成一个fold时打开结果调整剩余单元。
- 旧20个EPO、旧8个适配和新12个FAIR结果分别命名，不覆盖历史。
- source-validation的191次出现来自56个不同提供ID；bootstrap应保留跨context同ID关联，不能制造191独立样本。单seed无法证明训练随机性稳健。
- 所有目标域历史已暴露，不称新盲测。不得依据target给每域挑不同方法或构造oracle路由。

## 8. 主要对比与一次性交付

主比较为B0-FAIR分别对CP-VIQ-FAIR与BMF-VIQ-FAIR。原B0作为历史对照，不代替同一新runner下B0-FAIR。

同时报告四域等权与电池等权，但以原四域等权为主；固定逐域、逐电池改善比例、近端101–200、远端501–1000及同电池交集。空窗口NA。可作四次逐域删除敏感性，仅为描述，不能据结果删除RWTH或其他目标。

必须回答：
1. 在较充分且一致上限的优化预算和统一anchor相对权重下，旧平均优势是否保留？
2. HUST/RWTH与ISU/MATR的反向排序是否保留？
3. 哪些配置依旧受预算约束，哪些按预设patience结束？
4. 优势是否仍只是端到端系统差异，而没有隔离骨干和预测头？

主要决策不依赖任意选出来的“足够好”单域：
- 若B0对两个对照在source和target的四域宏MAPE/MAE方向一致，且不由单一域完全主导，列为有待多seed确认的整体优势；不是算法创新证明。
- 若总体仍胜但逐域交叉明显，定位为平均风险与域风险的取舍，保留全部反例。
- 若优势明显缩小/消失，接受更正后的比较，不以继续改模型追逐旧胜幅。
- 若比较受训练上限/数值错误约束，明确哪个单元受限，不能把受限结果写成全架构失败。

交付包含 `FAIR_COMPARISON_LOCK.json`、`LOSS_SCALE_TESTS.json`、12行`TRAINING_LEDGER.csv`、逐域/全程/同电池窗口表、验证选择封存、可独立复算预测及`RESEARCH_DECISION.md`。原始数据与大权重继续按私有工件策略存放。

## 9. 证据文件与研究定位

复用提交73526e1a中的：
- `report/viq4lodo_baselines_attribution_v1/CROSS_ARCHITECTURE_FINDINGS.md`
- `report/viq4lodo_baselines_attribution_v1/BASELINE_ADAPTATION.md`
- `report/viq4lodo_baselines_attribution_v1/FINAL_SCIENTIFIC_REVIEW.md`
- `report/viq4lodo_baselines_attribution_v1/P0_INDEPENDENT_FINDINGS.md`
- `results/viq4lodo_baselines_attribution_v1/TRAINING_LEDGER.csv`
- `results/signal_only_4lodo_epo_v1/TRAINING_LEDGER.csv`
- `scripts/viq4lodo_baselines_attribution/adapters.py`
- `scripts/signal_only_4lodo_epo/model.py`

原论文定位：BatteryMFormer, arXiv:2605.27044，包含老化条件先验、共享退化pattern memory及双视图输入。当前是明示VIQ-only适配，不是原论文全部输入/协议复现。预测函数共享/基展开已有N-BEATS等先例（arXiv:1905.10437），不得把普通连续预测头独自命名为原创。

优势：保留纯VIQ与4LODO，围绕已有正向模型确认效果，修正已经明确存在的目标权重/优化预算混杂，没有引入另一套未经验证的新算子。风险：仍单seed、已曝光目标、方法自有辅助和预测头差异仍在，同update数不等于同计算或同最优训练；本轮不能直接保证原论文SOTA优势或CCF录用。
