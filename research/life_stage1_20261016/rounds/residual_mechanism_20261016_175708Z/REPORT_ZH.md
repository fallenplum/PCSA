# 一次性残差机制判别：S、S+真实W、S+置换W

**判定：INCONCLUSIVE_NO_GO_STOP_SCALAR_WAVE。** 停止当前scalar-wave路线；不增加seed、改K、换置换或叠加架构抢救。

## 冻结设计与数据边界

沿用上一轮K100、v10总寿命标签、HUST 28/9/10/15与MATR 61/20/21/34的fit/select/calibration/development划分，3 seed为42/2024/3407。只读复用物理幅值缓存、FIT-only缩放、6个全FIT ET及18个FIT-cell OOF森林预测；新增18个神经拟合、0森林拟合、0原始曲线提取。旧直接loglife目标的S/S+W模型以及W-only残差模型均不等价于本轮，故不冒称复用。
A为S242统计量残差MLP，B为S242+同电芯真实W残差，C与B架构相同但W按源及split内固定无自身配对置换，S仍为本电芯。映射只用身份、不用标签；同一映射用于三个优化seed。无跨源或跨split借用，原始无约束置换的自身配对风险及拒绝次数见PERMUTATION_AUDIT.json。本轮不是重复随机置换显著性检验，C也不是可部署预测器。
全部残差目标严格为FIT内log(y)-log(ET_OOF)；只在selection/calibration/development合成时使用全FIT ET。所有fold身份、输入哈希及不含in-sample伪残差的证据见REUSE_AND_TARGET_AUDIT.json。fit误差诊断也用OOF基值合成。
A先完成6次拟合，之后仅按selection平均MAPE在Ridge、ET、旧S-only直接预测MLP和A残差之间锁定最强非波形基线，再启动B/C。calibration未用于训练、缩放、checkpoint或基线选择；officialtest未读未评分。development已曝光，本轮结论仅探索性。

## selection锁定的非波形基线

| 来源 | 最强非波形基线（限定候选池） | selection平均MAPE % |
|---|---|---:|
| HUST | A_stats_residual | 12.018 |
| MATR | previous_stats_mlp | 14.451 |

完整排名及锁定时间见BASELINE_SELECTION_LOCK.json，不按development选择模型。

## development三seed MAPE（%）

| 来源 | 模型 | seed42 | seed2024 | seed3407 | 平均 |
|---|---|---:|---:|---:|---:|
| HUST | Ridge | 14.598 | 14.598 | 14.598 | 14.598 |
| HUST | ExtraTrees | 11.880 | 11.899 | 11.487 | 11.755 |
| HUST | previous_stats_mlp | 10.580 | 8.481 | 10.684 | 9.915 |
| HUST | A_stats_residual | 13.164 | 11.841 | 13.207 | 12.737 |
| HUST | B_stats_real_wave | 12.763 | 12.882 | 11.446 | 12.364 |
| HUST | C_stats_permuted_wave | 12.516 | 12.675 | 11.648 | 12.280 |
| MATR | Ridge | 14.638 | 14.638 | 14.638 | 14.638 |
| MATR | ExtraTrees | 11.723 | 10.916 | 11.315 | 11.318 |
| MATR | previous_stats_mlp | 11.209 | 11.548 | 11.260 | 11.339 |
| MATR | A_stats_residual | 14.116 | 13.858 | 13.853 | 13.942 |
| MATR | B_stats_real_wave | 15.421 | 15.982 | 11.967 | 14.456 |
| MATR | C_stats_permuted_wave | 16.027 | 16.190 | 11.951 | 14.723 |

Ridge是同一个确定性拟合，表中为便于配对重复列值，未重复训练。全部selection/calibration/development与fit诊断的MAE、RMSE、risk20见metrics_by_seed.csv。

## 配对cell bootstrap与一次性门

正增益=baseline MAPE−B MAPE，单位pp。同cell在所有seed上配对重采样2000次，不把seed或周期当独立样本。预先将两源×三对照计为6个比较，用Bonferroni的单项99.1667%区间形成族95%门，同时报告未调整95%区间；重复的基线比较仍保守计数。近尾bootstrap分位数分辨率有限，且开发已曝光，不能当确认性推断。

| 来源 | 比较 | 相对增益% | 增益pp | 未调整95%CI pp | 族95%门区间 pp | 正向seed | 通过 |
|---|---|---:|---:|---|---|---:|---|
| HUST | B_vs_A (A_stats_residual) | 2.93 | 0.374 | [-1.727, 2.301] | [-2.280, 2.966] | 2/3 | False |
| HUST | B_vs_C (C_stats_permuted_wave) | -0.68 | -0.084 | [-0.543, 0.426] | [-0.672, 0.639] | 1/3 | False |
| HUST | B_vs_selection_locked_nonwave (A_stats_residual) | 2.93 | 0.374 | [-1.727, 2.301] | [-2.280, 2.966] | 2/3 | False |
| MATR | B_vs_A (A_stats_residual) | -3.69 | -0.514 | [-2.118, 1.219] | [-2.710, 1.848] | 1/3 | False |
| MATR | B_vs_C (C_stats_permuted_wave) | 1.81 | 0.266 | [-0.030, 0.539] | [-0.139, 0.649] | 2/3 | False |
| MATR | B_vs_selection_locked_nonwave (previous_stats_mlp) | -27.49 | -3.118 | [-5.835, -0.267] | [-6.653, 0.638] | 0/3 | False |

六项均须相对改善≥5%、至少2/3seed正向、族区间下界>0、MAE/RMSE不恶化，且18单元全部120epochs/19次selection。跨零或控制可解释收益即INCONCLUSIVE/NO_GO，停止分支。此门在任何新拟合前保存。

逐seed的改善与未调整配对95%CI：

| 来源 | 比较 | seed | 改善pp | 95%CI pp |
|---|---|---:|---:|---|
| HUST | B_vs_A | 42 | 0.400 | [-1.964, 2.890] |
| HUST | B_vs_A | 2024 | -1.041 | [-4.514, 2.481] |
| HUST | B_vs_A | 3407 | 1.761 | [-1.871, 5.224] |
| HUST | B_vs_C | 42 | -0.248 | [-0.747, 0.235] |
| HUST | B_vs_C | 2024 | -0.206 | [-0.377, -0.022] |
| HUST | B_vs_C | 3407 | 0.202 | [-1.238, 1.606] |
| HUST | B_vs_selection_locked_nonwave | 42 | 0.400 | [-1.964, 2.890] |
| HUST | B_vs_selection_locked_nonwave | 2024 | -1.041 | [-4.514, 2.481] |
| HUST | B_vs_selection_locked_nonwave | 3407 | 1.761 | [-1.871, 5.224] |
| MATR | B_vs_A | 42 | -1.305 | [-4.528, 1.745] |
| MATR | B_vs_A | 2024 | -2.124 | [-4.303, 0.335] |
| MATR | B_vs_A | 3407 | 1.886 | [-0.694, 4.479] |
| MATR | B_vs_C | 42 | 0.606 | [-0.150, 1.306] |
| MATR | B_vs_C | 2024 | 0.209 | [-0.045, 0.491] |
| MATR | B_vs_C | 3407 | -0.016 | [-0.061, 0.030] |
| MATR | B_vs_selection_locked_nonwave | 42 | -4.212 | [-8.812, -0.035] |
| MATR | B_vs_selection_locked_nonwave | 2024 | -4.434 | [-8.144, -0.698] |
| MATR | B_vs_selection_locked_nonwave | 3407 | -0.707 | [-3.081, 1.627] |

## 执行、算力与限制

18单元完整=True，更新次数/训练顺序匹配=True，失败0。A/B/C参数量为8865/8473/8473；A约8800 MAC/电芯，B/C约3.536M，参数和selection机会匹配不代表等算力。全部实际单元耗时、训练loss和稳定性诊断保留在NEURAL_UNITS.json。训练loss相对变化仅诊断，不事后加轮或改门。
测试8项通过。模型及输入核查阶段89.250秒，分析0.438秒，含测试实际compute约94.440秒（上限900秒）。编程及准备墙钟约547.2秒；发布耗时另存最终publication核验回执，不混入compute。
资源预检为32逻辑CPU、约10%使用、10.4GiB可用内存；启动前复查为16%/12.59GiB。使用CPU1线程、BELOW_NORMAL、单任务，GPU未使用。用户run_n46.py只观察，不终止、不修改；本轮没有运行N46、InvConv、TimeDART，不改标签。第一次启动在任何拟合前因Windows优先级64位句柄绑定失败而退出；修订哈希与失败日志保留，未改协议、门槛或训练设置，也未重复任何拟合。
缓存、原始/逐电池数值标签与预测、权重、详细训练曲线保持local_private。本轮不补做其他控制或新seed；若未过门，可停止当前scalar-wave路线并单独规划PCSA轨迹任务，不能把本轮负结论推广成所有波形或所有任务均无效。


## Public archive scope

The detailed private-input inventory, per-file reuse records and OOF/target fingerprints remain local. The public package contains code, frozen protocol and baseline selection, identity-only permutation controls, all aggregate results and intervals, tests and failure records. No private input metadata is repackaged or uploaded. Scientific results and the stopping decision are unchanged.
