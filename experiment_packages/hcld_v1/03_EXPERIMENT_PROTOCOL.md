# 03 实验推进协议

## 1. 各阶段都是什么

P0：真实数据/代码合同与source-only调试；不打开inner/outer评分。

P1：固定四历史source-internal task，seeds42/2024，七种模型，每种单配置，共56新fit；所有source选择完成后才统一评分该批inner。不是新盲测，也不是56个独立数据集。

P2：有条件补模块与骨干比较。不把“默认full失败”误解为每个模块都失败；最多做有证据的两次科学修订，不无穷随机组合。

P3：独立检验物理趋势头/必要时ODE，以及跨种子、跨域/外部数据验证。不是P1自动运行的部分。

本包是proposal，实际开训前写execution lock，登记代码、数据、角色、source scaler、超参、选择暴露、source/inner加载界面、Git提交、dirty patch。与历史review-only锁不混用；用户交给Codex后采用新的工作分支与执行身份。

## 2. P0具体检查

工程：输入形状/单位/缺失、阶段边界、周期号映射、完整和截断对象前缀一致、未来扰动不变；模型forward不收future/IDs/EOL。全RAW missing回退S，all−inf attention不发生；无效NaN在算术前清除。相同raw表示的ΔZ为0。

模型：区域query不是1个key；attention行和1（有效行），region query有非零梯度；region跨记录参数共享；query/time/quality实际在计算图；所有宣称训练的参数至少按组有梯度，实际参数数/MAC/VRAM由代码测量，不先编造。

优化：每effective batch一次AdamW更新。固定8条source-train电池、无dropout、最多300 updates，比较训练误差是否明显降低；这是debug fit必须计数并丢弃权重，不作为效果。不能以必须0误差为数据门；标签噪声/模型偏置可能阻止完全拟合。若不下降，先查索引、单位、梯度和学习率。

数据可观测增量不设前置PASS：Ridge/RAW探针不赢不能阻止learned architecture。输入合法性、有限loss、正确角色与可执行代码是硬要求。

OOM：先physical batch8/effective32，accumulate4；无BatchNorm。按整个effective batch的有效query数归一化microbatch loss，不简单平均分母不同的loss。所有对照匹配有效更新数。profile后可选不积累batch32，须新配置记载；不因OOM只缩小候选数据或删除长样本。

## 3. P1固定矩阵

| ID | 内容 | 解释 |
|---|---|---|
| B_S | 强SOH MLP | 诊断强基线，不是唯一文献对手 |
| B_R | 区域RAW演化+SOH100 anchor | 不含完整SOH历史 |
| B_CAT | 同双编码器普通concat，joint+aux | 普通融合控制 |
| H_FIXED | 固定位置区域+健康查询，无soft quality，无预热 | 位置对应假设控制 |
| H_ALIGN | 内容区域+健康查询，无soft quality，无预热 | 基础新结构 |
| H_FULL | H_ALIGN+soft quality+30epoch分支预热 | 事前主候选 |
| B_BMF | 完整BatteryMFormer同信息适配 | 近邻文献基线 |

四task：outer_HUST/inner_ISU_ILCC；outer_ISU_ILCC/inner_MATR；outer_RWTH/inner_Stanford_2；outer_MATR/inner_Tongji。原角色ID保留，数据C版本合法性改变cohort则统一登记并所有模型重训；不能保证仍为415，需实测。

7×4×2=56只是**单配置完整运行单元数**，不包含P0 debug、source-only调参、恢复重启、后续消融。所有这些分别计数。不复用旧数据版本的SOH_MLP分数为新fit。

若quality缺乏可构造的有效变化：H_FULL不能假装测试了有效quality模块；设documented decision，主候选转为H_ALIGN+warm，新revision在inner之前登记。全常数quality是机制不适用，不是整个研究停止理由。

B_BMF保留原双视图、decoder、memory和合法辅助loss。严格表不提供材料/温度/text aging embedding等额外信息；常量/缺失condition路径明示为同信息适配，不能冒充原生完整信息模型。原生metadata版本只另列辅助表，有则给所有允许metadata模型相同信息，不混排。

B_ENS用B_S/B_R现成source-validation预测确定task级a，不需新neural fit；把选择5个权重和两个模型推理成本写进账本。

## 4. 默认训练

共同新结构：AdamW lr3e−4，weight_decay1e−4；bias、norm不decay，特殊SSM参数沿官方分组。FP32/TF32off，effective batch32，global grad_clip1。模型非分离梯度方案，不要求联合模型SOH主干最终hash与B_S相同。

训练上限300epoch，最早停止80，patience40。预热版本30+最多270，非预热300。source-validation选checkpoint；预热版本epoch31起才作为joint候选；记录全部source-val和train history。原始40epoch snapshot仅预算诊断，不按inner挑预算。

loss初始保留原128 query、原query rounding、有效点masked MSE（encoded SOH），所有同机制对照相同。不要这轮又同时改dense、per-battery normalization、Huber、domain-balanced sampling。指标仍在完整合法未来上算逐电池MAPE→等域平均；loss/metric权重不完全相同是已知限制，若诊断证据支持可单列新objective版本。

B_BMF等文献模型允许原生推荐优化与必要source-only学习率调整，给足训练预算；这类是性能比较，不作为严格单模块因果对照。核对官方数据构建和future exposure，不能直接运行每epoch读test的原runner。

每类最多3个source-only学习率配置（1e−4/3e−4/1e−3）可在开inner前登记。单配置默认先运行；只有非有限/长期不下降/明显未收敛等source证据才扩。最多三配置意味着56主单元可扩为168训练单元，不许把超参搜索藏在56里。不能只对新模型搜索而不给重要baseline相同开发机会。

## 5. 必须输出的诊断

每epoch：joint/S/RAW train和source-val指标，loss项，RAW encoder梯度norm/RMS与相对update norm，attention entropy、region间相关度、有效覆盖，学习率/updates/VRAM/time。梯度绝对值小不等于模态忽略，需结合R分支单独训练、输出敏感性和配对性能。

最终：每电池×seed预测/误差、各域分数、四时段101–200/201–500/501–1000/1001+的支持量和误差、selected/budget40权重及hash、逐版本数据/代码身份、model total/active参数、batch1与32真实部署延迟（只计算必要前向）、OOM/NaN/solver失败率。

只按source规则选代表性可视化，不只挑成功电池。保存预测曲线以便观察bias、幅值、拐点位置、噪声；没有独立标注的knee只能叫曲率/转折代理。

## 6. P1之后不是机械PASS/STOP

效应g=control_MAPE−candidate_MAPE，正值有利。主对照B_S、B_CAT、B_BMF逐一报告，不按目标域事后挑最弱对照。内部资源参考δ=0.05pp、worst-domain harm0.20pp，不是显著性或录用标准，也不是要求每个模块都达到δ。

- ENGINEERING_BLOCKED：输入/梯度/脚本错；修实现，重做受影响组，不作为机制否定。
- PROMISING：整体相对强对照有实用正信号、两seed大致一致、损害可解释且未超预设上限，进入最小P2。
- INCONCLUSIVE：点估计接近0或CI宽/seed相反；不可宣称无效或等效。可一次追加seed3407并复用原两seed，同超参，不搜seed。未新增数据独立性。
- COMPONENT_SIGNAL：较简单H_ALIGN/H_FIXED/B_CAT较full好且本身有实用信号，允许重新登记简化候选；full的失败记录不变，必要时为新候选保留后续未用于选择的确认集。
- STOP_CURRENT：无工程问题，合理训练和最多两轮证据驱动修订后，仍无净收益；或区间已排除预设实用增益。停止当前实现，不判整个RAW/SSM方向无效。

既有四域已反复暴露，P1/P2都是开发证据。新split/新seed不能恢复独立盲测身份。所有根据inner的修改都登记“post-inner exploratory revision”；最终确认尽量在另外未评分来源或新外部队列上进行，且检查身份/预训练重叠。

## 7. P2最小消融按claim安排

区域claim：H_FULL改固定区域、region独立跨cycle置换（相同信息但破坏演化对应，既有固定全局置换不一定改变attention）、early pooling；普通CNN容量对照。

健康query claim：去SOH仅time query；去time仅SOH query；普通concat；B_ENS。不能以单key attention替代多region控制。

训练/quality的2×2：H_ALIGN、H_ALIGN+quality、H_ALIGN+warm、H_FULL。P1复用两角，新增两角2×4×2=16 fits。若quality无variation则本因子退化/不主张，不凑表。

RAW特异性：null/raw整段错配，在source-only按合法SOH与可比已观测I/phase描述分层（不能伪造温度/材料相同），相同配对用于全部组；要区分重新训练与固定权重干预。条件缺失时只讲预测对应，不讲电化学因果。

骨干按需要最多选两种替代者（TCN、Mamba2、mLSTM），每种4×2=8 fits；固定region接口、loss、head。并非四类骨干全自动穷举。胜出的骨干只说明具体设置有效，不证明同一复杂度下普适优势。

## 8. 物理、鲁棒与确认

P3物理头最多signed/positive两个新版本，每个4×2=8 fits；对最强SOH-only也给予同样先验，以分离物理decoder本身与RAW融合价值。ODE仅在离散/时间网格问题确有动机时另开一个版本。

只做source定义的输入记录缺失鲁棒性：phase丢失、patch随机mask率0/10/30%、受控VIQ记录噪声（尺度由source前缀统计预定），每个模型相同污染、不按污染分数挑候选。SOH保留的场景名写清；质量量必须从污染后有效来源重算。合成污染不是实际现场数据，也不是证明所有未来工况安全。

最终完整Li LODO：一个冻结候选、完整BatteryMFormer、BatteryLife的CPTransformer、同任务适配PatchTST、SOH/ensemble和关键消融；DLinear/FE可作补充参考。明确“原论文复现”与“同信息任务适配”的差别，不混用预训练/材料/未来条件预算；每模型10×3=30 fits，具体模型数×30列清单后再启动。所有域含微小域都披露样本量，不通过删域改善macro。Na/Zn不是自动次级测试，需新的化学/容量定义合同。

统计按匹配battery/seed计算，先同电池跨seed平均再域等权；分层bootstrap使用同一抽样索引配对所有模型，报告域/电池/seed有限性。三seed不能被当成三个独立数据集，来源重复电池不重复计算样本数。CI跨0不等于等效；若做显著性，多模型比较校正并以实用效应为主。
