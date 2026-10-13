# N37 物理对齐早期变化的条件预测信息审计

## 1. 主结论

**NO_STABLE_CONDITIONAL_INCREMENT_UNDER_LOCKED_ALIGNMENT**。这是统计探针的开发域证据，原SADT的编码器、Transformer、direct anchored预测head和选中权重没有修改。没有训练新forecasting架构；不能把Ridge收益称为SADT提升。

主alpha100在完整SOH历史以上有平均增量，但控制早期Q(V)和操作条件后只剩0.048844pp，3/6域正向；相对SOH100-only增益为-0.053710pp，方向为负。真实对应与域内固定效应有部分正信号，不宜说“变化毫无信息”；也不能称“信息已稳定跨域转移”。

## 2. 只读追溯与原任务

四组source-train白名单复用N36，读取其并集520个BatteryLife标准化PKL，共38.257GB。原文件以rb打开并记录内容SHA，前后大小和mtime一致；没有对raw或canonical缓存写入。每个任务只使用自身source-train IDs，其他任务碰巧是source的同一文件也不得进入其inner/outer模型。pickle反序列化读取整文件字节，特征只接收前100个观测slot，未声称OS没读未来字节。

锁定K=100、完整未来真实SOH轨迹（.8+.2encoded）、128个固定物理query100:4999、原查询插值和SOH100 anchor。Probe训练用各query的masked监督，不与SADT神经网络的原优化过程等价；全有效未来点均参与最终MAPE，不能以稀疏query评分代替完整轨迹评分。训练不足五条标签的query承接最后已支持query的预测，尾部误差仍计入，覆盖见逐电池表。

## 3. 采样轴、相位、单位与缓存

原PKL字段为V、A、Ah、s；本机各dataset转换代码和SHA逐项追溯于UNIT_CONVERSION_CODE_TRACE.json。Tongji/HUST/CALCE包含mA→A等转换；部分Ah是I×dt积分衍生量，不能当独立传感器测量。float64容器和字段spacing只证明数值存储，不能证明传感器精度；仪器采集文件及校准没有独立核验。raw SOC_interval是协议范围，legacy SOC由容量构造，不是实测SOC。

本机time_normalization_utils还包含按dataset名缩放时间、修复reset和压缩>300s间隔的逻辑，原PKL究竟由哪个版本转换没有唯一证明；因此未自动改正时间或将I×dt一致性当原始计时无误的证明。代码边界见TIME_NORMALIZATION_CODE_BOUNDARY.json。抽样phase失败例（ILLUSTRATIVE_PHASE_FAILURES.json）显示负电流段包含多档/变化电流；HUST/MATR/RWTH全部未通过本轮完整负电流段恒流规则，不是证明这些域的电池曲线不可物理对齐。没有后验重新切片来救门禁。

canonical V/I/Q为float16，电流经名义Ah归一化为C-rate，新增normalized coordinate不是SOC。原cache key对capacity与protocol_soc发生碰撞=True；扩大到29个source样本，两分支重建对比如下，不能扩大为全部corpus的唯一分支证明：

| branch | sampled_batteries | min_exact_fraction | mean_exact_fraction | max_abs_difference |
|---|---|---|---|---|
| capacity | 29 | 1.000000 | 1.000000 | 0.000000 |
| protocol_soc | 29 | 0.752444 | 0.988397 | 0.117188 |

新变化特征不读旧resampling cache，不改cache键；按实际V点重新插值，明确相位和电流匹配，无外插、无索引轴伪装物理轴。

## 4. 可信对齐范围与失败

slot6–10与96–100各至少三条合格放电曲线；最长连续负电流段至少20点，电流CV≤0.10，Ah和电流积分相对差≤0.20，时间单调、容量回退和电压上跳受限，早晚电流相对差≤0.10或绝对差≤0.02C。固定3.1–3.4V七点至少五点共同支持，容量按名义Ah归一化。不同化学体系相同V不代表同SOC或同反应，未做温度匹配，不宣称物理因果。

| domain | source_union_batteries | raw_bytes | aligned_eligible | aligned_fraction |
|---|---|---|---|---|
| CALCE | 5 | 95196776 | 5.000000 | 1.000000 |
| HUST | 40 | 2174007977 | 0.000000 | 0.000000 |
| ISU_ILCC | 128 | 15594241669 | 23.000000 | 0.179688 |
| MATR | 93 | 4729703537 | 0.000000 | 0.000000 |
| MICH | 27 | 509619193 | 27.000000 | 1.000000 |
| RWTH | 43 | 2327063590 | 0.000000 | 0.000000 |
| SNL | 29 | 235184576 | 12.000000 | 0.413793 |
| Stanford_2 | 91 | 9999450013 | 91.000000 | 1.000000 |
| Tongji | 62 | 2587946865 | 62.000000 | 1.000000 |
| UL_PUR | 2 | 4629682 | 1.000000 | 0.500000 |

| domain | feature_status | batteries |
|---|---|---|
| CALCE | ELIGIBLE | 5 |
| HUST | INSUFFICIENT_VALID_EARLY_CYCLES | 40 |
| ISU_ILCC | ELIGIBLE | 23 |
| ISU_ILCC | INSUFFICIENT_COMMON_VOLTAGE_SUPPORT | 104 |
| ISU_ILCC | INSUFFICIENT_VALID_LATE_CYCLES | 1 |
| MATR | INSUFFICIENT_VALID_EARLY_CYCLES | 93 |
| MICH | ELIGIBLE | 27 |
| RWTH | INSUFFICIENT_VALID_EARLY_CYCLES | 43 |
| SNL | ELIGIBLE | 12 |
| SNL | INSUFFICIENT_COMMON_VOLTAGE_SUPPORT | 1 |
| SNL | INSUFFICIENT_VALID_EARLY_CYCLES | 16 |
| Stanford_2 | ELIGIBLE | 91 |
| Tongji | ELIGIBLE | 62 |
| UL_PUR | ELIGIBLE | 1 |
| UL_PUR | INSUFFICIENT_COMMON_VOLTAGE_SUPPORT | 1 |

质量失败是这个对齐方案的覆盖限制，可能存在假阴性；不是判定该dataset无退化信息。没有利用未来标签调整窗口、网格或质量阈值。

UL_PUR仅一块合格电池，不能构造域内不同电池错配，因此四个task均从所有cell的共同子集中排除并记录BLOCKED_SINGLETON_WRONG_CONTROL；没有把它作为有效第七个迁移域。低覆盖域的源内留域证据不等于原outer LODO的新确认。

## 5. 简单条件Probe

Q0=SOH100；Q1=完整100点SOH历史；Q2=Q1+早期Q(V)+观测电流和电压范围+可用性；Q3=Q2+真实跨圈delta Q(V)；Q4=Q2+同dataset、同CV分区错配delta；Q5=Q2+同维固定随机列。所有cell相同电池子集，训练分区独立填补和StandardScaler。alpha100主分析和10敏感性均预注册，不挑更好的alpha。只有域内固定效应辅助诊断提供共同dataset ID；跨dataset主检验完全不输入ID。

| CV | alpha | cell | mape_percent |
|---|---|---|---|
| SOURCE_DOMAIN_LODO | 10.000000 | Q0 | 3.181541 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q1 | 3.205189 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q2 | 2.938958 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | 2.904140 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q4 | 2.991134 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q5 | 2.941968 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q0 | 3.010197 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q1 | 3.148309 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q2 | 3.112751 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | 3.063907 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q4 | 3.125147 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q5 | 3.130463 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q0 | 1.578598 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q1 | 1.530660 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q2 | 1.505306 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | 1.429921 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q4 | 1.497684 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q5 | 1.547529 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q0 | 1.808264 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q1 | 1.686884 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q2 | 1.562397 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | 1.503852 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q4 | 1.563963 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q5 | 1.574028 |

## 6. 配对转移与dataset confounding

逐电池配对→task/domain平均→unique domain等权，重复任务不算新独立域。域bootstrap仅探索区间，没有确认性p值。下面包括源内LODO和同域不同电池留出+共同dataset固定效应：

| CV | alpha | candidate | control | unique_domains | mean_gain_pp | positive_domains | worst_domain_gain_pp | exploratory_domain_bootstrap_low_pp | exploratory_domain_bootstrap_high_pp |
|---|---|---|---|---|---|---|---|---|---|
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | Q0 | 6 | -0.053710 | 3 | -0.698962 | -0.388312 | 0.324684 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | Q1 | 6 | 0.084402 | 3 | -0.290036 | -0.136121 | 0.385073 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | Q2 | 6 | 0.048844 | 3 | -0.146864 | -0.069560 | 0.178482 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | Q4 | 6 | 0.061240 | 5 | -0.030959 | 0.012938 | 0.106830 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q3 | Q5 | 6 | 0.066556 | 4 | -0.103626 | -0.047371 | 0.188020 |
| SOURCE_DOMAIN_LODO | 100.000000 | Q2 | Q1 | 6 | 0.035558 | 3 | -0.288916 | -0.172175 | 0.262242 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | Q0 | 6 | 0.277401 | 3 | -0.724002 | -0.273969 | 0.873872 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | Q1 | 6 | 0.301048 | 5 | -0.750246 | -0.201100 | 0.778063 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | Q2 | 6 | 0.034818 | 3 | -0.175575 | -0.077660 | 0.147838 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | Q4 | 6 | 0.086994 | 5 | -0.118313 | -0.009212 | 0.170058 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q3 | Q5 | 6 | 0.037828 | 4 | -0.215016 | -0.098944 | 0.165930 |
| SOURCE_DOMAIN_LODO | 10.000000 | Q2 | Q1 | 6 | 0.266231 | 5 | -0.747849 | -0.200512 | 0.698425 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | Q0 | 5 | 0.304411 | 5 | 0.032742 | 0.101293 | 0.548140 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | Q1 | 5 | 0.183031 | 5 | 0.027712 | 0.085640 | 0.294312 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | Q2 | 5 | 0.058545 | 4 | -0.012249 | 0.007510 | 0.128066 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | Q4 | 5 | 0.060110 | 3 | -0.056350 | -0.021068 | 0.171499 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q3 | Q5 | 5 | 0.070176 | 4 | -0.013480 | 0.013764 | 0.138939 |
| WITHIN_DATASET_FIXED_EFFECT | 100.000000 | Q2 | Q1 | 5 | 0.124487 | 4 | -0.057454 | -0.001961 | 0.258481 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | Q0 | 5 | 0.148677 | 5 | 0.007993 | 0.055846 | 0.241509 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | Q1 | 5 | 0.100740 | 4 | -0.029279 | 0.020422 | 0.209028 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | Q2 | 5 | 0.075386 | 3 | -0.012197 | -0.003500 | 0.202427 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | Q4 | 5 | 0.067764 | 4 | -0.059867 | -0.020920 | 0.199169 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q3 | Q5 | 5 | 0.117608 | 5 | 0.004940 | 0.023885 | 0.232059 |
| WITHIN_DATASET_FIXED_EFFECT | 10.000000 | Q2 | Q1 | 5 | 0.025354 | 2 | -0.228244 | -0.124288 | 0.181427 |

## 7. 冻结门禁与架构决策

{
  "100.0": {
    "PASS": false,
    "checks": {
      "four_unique_domains": true,
      "beats_full_SOH_history": true,
      "beats_SOH_operating_static": false,
      "positive_domain_fraction": false,
      "worst_domain_bounded": true,
      "beats_wrong_correspondence": true,
      "within_dataset_increment": true
    }
  },
  "10.0": {
    "PASS": false,
    "checks": {
      "four_unique_domains": true,
      "beats_full_SOH_history": true,
      "beats_SOH_operating_static": false,
      "positive_domain_fraction": false,
      "worst_domain_bounded": false,
      "beats_wrong_correspondence": true,
      "within_dataset_increment": true
    }
  }
}

只有两个alpha都通过全部门禁，才称具有稳定条件信息。当前是否GO由GATE_STATUS.json机械决定。尚未证明固定SADT可利用变化特征，也未证明新架构或六baseline论文收益；统计门未过就不自动追加MLP或更复杂架构挽救。

## 8. 优势、风险与置信度

优势：原始内容SHA、read-only统计核对、显式相位/电压/电流约束、完整SOH与操作条件控制、未见source dataset、域内固定效应、错配和等维噪声对照、完整未来轨迹计分。

风险：严格筛选改变有效研究总体；小域不足，温度/采集校准不完整，当前状态不能消除所有工况影响；跨化学共同电压窗只支持局部物理可比；源域已反复暴露且物理同胞身份未独立去重。Ridge负结果可能来自线性能力或长尾外推限制，不能断言互信息为零。代码/只读和缓存诊断置信度高，广义退化机制结论置信度低。

## 9. 资源与复现

raw追溯314.4s，探针5.7s；实际288个cell×CV×alpha拟合、内部masked多输出Ridge solver拟合5064次。GPU forecasting fits=0。探针不保存大模型或临时曲线，仅保留小型特征与审计文本。lock SHA=336c65fa7abd7721ea921245f5f23f5e711f88d06588117ea821c5ad2caba652；实现NaN转换在任何标签读取和fit前修复，PRE_PROBE_IMPLEMENTATION_REPAIR.json记录原锁、修复锁及Git历史。

另有1次Ridge solver在单query输出形状错误后中止、没有完成评分，原日志保留，随后只修复二维shape并记录IMPLEMENTATION_RECOVERY。独立审计用无sklearn的正规方程每次重算8个cell、40条完整轨迹MAPE（不是新architecture），完成两次核验，累计308次独立线性解；第一次通过2147项，补入独立配对汇总与门禁核对后最终通过2176项。最终最大MAPE差为3.55e-15pp。DELIVERY_AUDIT.json记录单次核验，AUDIT_EXECUTION_HISTORY.json记录累计执行，不冒称首次拟合。六块source电池追加只读相位示例，没有额外预测训练。

命令：`python -X utf8 scripts/run_n37_source_trace.py`，`python -X utf8 scripts/run_n37_conditional_probes.py`，`python -X utf8 scripts/finalize_n37.py`，`python -X utf8 scripts/audit_n37_delivery.py`。使用tslib环境，OMP/MKL/OPENBLAS线程4；完成原始追溯后不重复扫描。旧N36原数据缓存按read-only本机路径引用，不上传原始数据。

## 10. 文献与下一步

[Severson等Nature Energy原文](https://doi.org/10.1038/s41560-019-0356-8)使用早期放电电压曲线；本轮借鉴物理Q(V)诊断，但没有复现其寿命分类任务。[BatteryLife官方仓库及源脚本](https://github.com/Ruifeng-Tan/BatteryLife)提供字段标准化和数据版本说明，其README披露过time_in_s修复。不能以脚本版本自动认定本机PKL就是某一公开版本。本轮只根据实际内容hash、单位一致性和相位质量判定可用性。

拓展思考：若质量门使部分域缺席，先补同相位、同电流、温度可知的原始prefix资源，再研究迁移；不要仅将容器升精度或更换网络当作恢复物理信息。你可能想知道：这些探针的全未来计分保留了无源标签支持尾部，未来长度只作评估监督mask，不会作为测试query的输入。
