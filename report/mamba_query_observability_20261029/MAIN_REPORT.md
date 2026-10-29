# Mamba 查询状态可观测性：完整研究报告

**主要决定：**本轮没有预算在完整主要判据下获得足以晋级的同信息增量；关闭当前固定 C→query C 架构候选。保留所有内部正负对照与通用查询头信号，后续焦点转向数据合同和 source-transfer 条件，不自动增加 U/basis、谱、seed、loss、骨干或模块。

**研究标签：**QUERY_OBSERVABILITY_NOT_SUPPORTED；CLOSE_FIXED_C_TO_QUERY_C_CANDIDATE；NOVELTY_NOT_YET_ESTABLISHED。

## 执行身份、预算与实际数量

固定起点 9dddcf66f0b3b4ea4cdc91ac685e20344eed4418，分支 codex/mamba-query-observability-20261029，执行锁 SHA256 6253ab03e55e403a93cbf05144ee7ddfd4e61c8ea3fb9b8e4705a1f186c74dba。P1 必执行12个 A 配置；P2 条件12个 B 配置；P3 条件12个 MATR 配置，上限36次新神经拟合。条件未启动不是失败，旧模型和原 V2 P3 停止记录不覆盖。

| 阶段 | 状态 | 授权 | 计划 | 启动 | 完成 | 失败/受限 | 未启动 | 成功更新 | 物理计费 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | COMPLETE | 是 | 12 | 12 | 12 | 0 | 0 | 5050 | 5050 |
| P2 | NOT_TESTED_GATED | 否 | 12 | 0 | 0 | 0 | 12 | 0 | 0 |
| P3 | NOT_TESTED_GATED | 否 | 12 | 0 | 0 | 0 | 12 | 0 | 0 |

| 启动 | 完成 | 失败/受限 | 条件未启动 | 授权未启动 | 成功更新 | 实际计费更新 | optimizer尝试 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 12 | 0 | 24 | 0 | 5050 | 5050 | 5050 |

| 物理成功更新 | AMP跳步 | 不确定/废弃计费更新 |
| --- | --- | --- |
| 5050 | 0 | 0 |

新增 Ridge 拟合 0，outer 评估 0，真实数据调试更新 0。CFIX 为同 selected 权重冻结干预，新增训练0，不计入神经拟合。恢复与不确定物理更新保留计费，不能通过重启清零；完成报告不等于全部配置成功。

每配置上限800成功更新、1000尝试，每25成功更新 source-validation，minimum200/patience6；AdamW lr3e−4、wd1e−4、batch32、clip1，原 masked Query MSE、128 query、V1.1 标签和 scaler。精度、TF32策略、实际峰显存与耗时按执行锁/receipt报告，不以官方融合实现效率替代本地测量。

## 信息合同、三个问题与可观测边界

主预算 A 仅前100条 provided VIQ/SOH/mask 与自身 SOH100 anchor；B 仅给新 U 投影增加预测时已知计划元数据，其他 V2 路径仍为 A。未来实测 VIQ、未来 SOH、寿命、未来有效长度和 test 统计不进入模型。不同预算分表，不将 B 改善冒充 A。provided records 不能自动等同于仪器物理循环。

依次判断：①FULL 对 PROJECTED 是否支持额外 C100 正交状态信息；②FULL 对 BYPASS 是否支持显式真实状态接口；③FULL 是否超过同信息最强 pooled Mamba、GRU 与 RAW/S Ridge。任一内部正对照不能覆盖强基线负结果。BYPASS 保留观测 SSM 递推和 z/C100，不是无 Mamba；三臂独立训练会共同适配，不能将其效果差写成同权重代数分解。

固定上下文/同权重下 FULL−PROJECTED=E(τ)TδC(τ)(S⊥)，CFIX 恰为0。整个 query 族直接状态可观测上界384，单 query T 输出128、W后64；不使用全部2048项状态。δC 范数≤0.5‖C0‖、Cq范数≤√1.25‖C0‖是读向量边界，不是SOH稳定。新正交初态通路 E·v/E·v² 在0和无穷远均消失；FULL−BYPASS 的平行起点项可持续，不能一概称所有记忆都会遗忘。

C0 投影不加 epsilon、不按 tiny 阈值丢弃；maxabs 缩放避免下溢。恰零 C0 定义投影、U、Cq 为零；仅 U 用 sqrt(norm²+1e−12) 平滑归一化。tiny-C 若有描述不改变分支/人口/准入。完整推导见 [OBSERVABILITY_AND_EQUIVALENCE](OBSERVABILITY_AND_EQUIVALENCE.md)。

## 源验证准入与测试评分的隔离

P2/P3 只由 source-validation 同人口风险与预登记条件决定，所有新增 test 读取均应晚于对应 phase 的完整选择 seal。新 test 是已暴露开发域的统一描述，不能路由模型、追加配置或修改阈值。MATR预算 A 优先，否则仅在 B 获准时按其预算；该预算由 source-validation 确定，不按 test 最优预算选择。

### P2 source-validation gate：NOT_APPROVED

| 条件 | 结果 |
| --- | --- |
| QSR_BYPASS_A | {"complete_matched_support": true, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": true, "near_worsening_at_most_5_percent_each_G": true} |
| QSR_PROJECTED_A | {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true} |

仅源验证的比较/授权凭证：

~~~json
{
  "CI_is_gate": false,
  "budget": null,
  "comparisons": {
    "QSR_BYPASS_A": {
      "CI_is_gate": false,
      "baseline": "QSR_BYPASS_A",
      "candidate": "QSR_FULL_A",
      "full": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_BYPASS_A",
        "baseline_mae": 0.01820983863530122,
        "baseline_model_seed_count": 2,
        "batteries": 26,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.017833436990212226,
            "candidate_mae": 0.017932391514170674,
            "gain_abs": -9.895452395844787e-05,
            "gain_rel": -0.005548819558044726
          },
          "42": {
            "baseline_mae": 0.018586240280390215,
            "candidate_mae": 0.018161577353501636,
            "gain_abs": 0.00042466292688857904,
            "gain_rel": 0.022848242596789636
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.022123886276440522,
            "candidate_mae": 0.022041284869227525,
            "gain_abs": 8.260140721299755e-05,
            "gain_rel": 0.003733584876584674
          },
          "G2": {
            "baseline_mae": 0.014295790994161922,
            "candidate_mae": 0.014052683998444785,
            "gain_abs": 0.0002431069957171371,
            "gain_rel": 0.017005494541464442
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.021565688398257184,
            "candidate_mae": 0.021751799585456196,
            "gain_abs": -0.00018611118719901246,
            "gain_rel": -0.00862996737048528
          },
          "G1/42": {
            "baseline_mae": 0.02268208415462386,
            "candidate_mae": 0.02233077015299885,
            "gain_abs": 0.00035131400162501103,
            "gain_rel": 0.015488612035388902
          },
          "G2/3407": {
            "baseline_mae": 0.014101185582167271,
            "candidate_mae": 0.014112983442885151,
            "gain_abs": -1.1797860717879805e-05,
            "gain_rel": -0.0008366573611228611
          },
          "G2/42": {
            "baseline_mae": 0.014490396406156573,
            "candidate_mae": 0.013992384554004419,
            "gain_abs": 0.000498011852152154,
            "gain_rel": 0.03436840775042996
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.018046984433836157,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 0.00016285420146506385,
        "gain_rel": 0.008943198494321528,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008270625852471705,
            "batteries": 4,
            "candidate_mae": 0.008186849964465358,
            "gain_abs": 8.377588800634675e-05,
            "gain_rel": 0.010129328723207815,
            "points": 1513,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.028320778402955053,
            "batteries": 3,
            "candidate_mae": 0.030267658458952296,
            "gain_abs": -0.001946880055997243,
            "gain_rel": -0.06874387519638589,
            "points": 7695,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.009719156749241762,
            "batteries": 4,
            "candidate_mae": 0.008987548749601117,
            "gain_abs": 0.000731607999640645,
            "gain_rel": 0.07527484312851743,
            "points": 3597,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.04218498410109357,
            "batteries": 3,
            "candidate_mae": 0.04072308230389132,
            "gain_abs": 0.0014619017972022502,
            "gain_rel": 0.03465455370799471,
            "points": 4456,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.004818843745121014,
            "batteries": 2,
            "candidate_mae": 0.004368108890865153,
            "gain_abs": 0.00045073485425586087,
            "gain_rel": 0.09353589327568905,
            "points": 998,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.023025871511170824,
            "batteries": 4,
            "candidate_mae": 0.022830988304687643,
            "gain_abs": 0.0001948832064831811,
            "gain_rel": 0.00846366255403775,
            "points": 1437,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.010482950610789825,
            "batteries": 3,
            "candidate_mae": 0.010439070131993296,
            "gain_abs": 4.388047879652808e-05,
            "gain_rel": 0.004185890063372335,
            "points": 1668,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.018855498109566025,
            "batteries": 3,
            "candidate_mae": 0.018572568666233046,
            "gain_abs": 0.0002829294433329792,
            "gain_rel": 0.015005142886649047,
            "points": 2402,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008287246274549053,
            "batteries": 4,
            "candidate_mae": 0.008280539871344817,
            "gain_abs": 6.706403204236044e-06,
            "gain_rel": 0.000809243864856782,
            "points": 1513,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.02878921738454566,
            "batteries": 3,
            "candidate_mae": 0.03224277843432805,
            "gain_abs": -0.003453561049782391,
            "gain_rel": -0.11996022690204482,
            "points": 7695,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.010700765482597215,
            "batteries": 4,
            "candidate_mae": 0.009266053165072945,
            "gain_abs": 0.0014347123175242702,
            "gain_rel": 0.13407567148888183,
            "points": 3597,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.04295110747680351,
            "batteries": 3,
            "candidate_mae": 0.03953370914124959,
            "gain_abs": 0.00341739833555392,
            "gain_rel": 0.07956484794715818,
            "points": 4456,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008254005430394354,
            "batteries": 4,
            "candidate_mae": 0.008093160057585898,
            "gain_abs": 0.00016084537280845572,
            "gain_rel": 0.01948694778127508,
            "points": 1513,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.027852339421364444,
            "batteries": 3,
            "candidate_mae": 0.028292538483576542,
            "gain_abs": -0.0004401990622120988,
            "gain_rel": -0.015804742845925514,
            "points": 7695,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.00873754801588631,
            "batteries": 4,
            "candidate_mae": 0.00870904433412929,
            "gain_abs": 2.8503681757021532e-05,
            "gain_rel": 0.003262206022238403,
            "points": 3597,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.04141886072538363,
            "batteries": 3,
            "candidate_mae": 0.041912455466533056,
            "gain_abs": -0.0004935947411494265,
            "gain_rel": -0.011917149156324476,
            "points": 4456,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.0050590715058357145,
            "batteries": 2,
            "candidate_mae": 0.004176972364199685,
            "gain_abs": 0.0008820991416360292,
            "gain_rel": 0.1743598880977497,
            "points": 998,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.02309473381401855,
            "batteries": 4,
            "candidate_mae": 0.022900619222655696,
            "gain_abs": 0.00019411459136285322,
            "gain_rel": 0.008405145213019312,
            "points": 1437,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.010998609203896807,
            "batteries": 3,
            "candidate_mae": 0.010884224230092054,
            "gain_abs": 0.00011438497380475247,
            "gain_rel": 0.01039994891028821,
            "points": 1668,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.01880917110087522,
            "batteries": 3,
            "candidate_mae": 0.018007722399070236,
            "gain_abs": 0.0008014487018049854,
            "gain_rel": 0.04260946415483948,
            "points": 2402,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.004578615984406314,
            "batteries": 2,
            "candidate_mae": 0.004559245417530621,
            "gain_abs": 1.9370566875692545e-05,
            "gain_rel": 0.004230659863518611,
            "points": 998,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.0229570092083231,
            "batteries": 4,
            "candidate_mae": 0.02276135738671959,
            "gain_abs": 0.000195651821603509,
            "gain_rel": 0.008522530954623441,
            "points": 1437,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.009967292017682842,
            "batteries": 3,
            "candidate_mae": 0.009993916033894537,
            "gain_abs": -2.662401621169458e-05,
            "gain_rel": -0.0026711383758458427,
            "points": 1668,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.01890182511825683,
            "batteries": 3,
            "candidate_mae": 0.019137414933395856,
            "gain_abs": -0.00023558981513902705,
            "gain_rel": -0.012463865984638509,
            "points": 2402,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.875,
        "improved_groups": 7,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 23766,
        "population": "all",
        "positive_split_seed_count": 2,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 8,
        "window": "full"
      },
      "individual_cell_errors_reconstructed": false,
      "issues": [],
      "near": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_BYPASS_A",
        "baseline_mae": 0.01221244304525866,
        "baseline_model_seed_count": 2,
        "batteries": 26,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.012116010016251774,
            "candidate_mae": 0.012095395676694121,
            "gain_abs": 2.0614339557653225e-05,
            "gain_rel": 0.0017014132152418362
          },
          "42": {
            "baseline_mae": 0.012308876074265545,
            "candidate_mae": 0.012678726636987905,
            "gain_abs": -0.0003698505627223597,
            "gain_rel": -0.03004746822462653
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.018983228471054596,
            "candidate_mae": 0.019450817629933614,
            "gain_abs": -0.0004675891588790185,
            "gain_rel": -0.024631698427482602
          },
          "G2": {
            "baseline_mae": 0.005441657619462724,
            "candidate_mae": 0.00532330468374841,
            "gain_abs": 0.00011835293571431371,
            "gain_rel": 0.021749427103059667
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.018943562472271785,
            "candidate_mae": 0.018921770166219834,
            "gain_abs": 2.1792306051950788e-05,
            "gain_rel": 0.0011503805624654174
          },
          "G1/42": {
            "baseline_mae": 0.019022894469837407,
            "candidate_mae": 0.019979865093647395,
            "gain_abs": -0.0009569706238099877,
            "gain_rel": -0.05030625730103034
          },
          "G2/3407": {
            "baseline_mae": 0.0052884575602317645,
            "candidate_mae": 0.005269021187168408,
            "gain_abs": 1.9436373063356528e-05,
            "gain_rel": 0.0036752442166718903
          },
          "G2/42": {
            "baseline_mae": 0.005594857678693684,
            "candidate_mae": 0.005377588180328413,
            "gain_abs": 0.0002172694983652709,
            "gain_rel": 0.038833784672070534
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.012387061156841012,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": -0.00017461811158235238,
        "gain_rel": -0.014298376740446364,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.004144048983739039,
            "batteries": 4,
            "candidate_mae": 0.0039406916681794385,
            "gain_abs": 0.00020335731555960052,
            "gain_rel": 0.049072131231450336,
            "points": 353,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.03858813429564145,
            "batteries": 3,
            "candidate_mae": 0.04039825849556944,
            "gain_abs": -0.0018101241999279871,
            "gain_rel": -0.04690882917686024,
            "points": 280,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.004104903638701708,
            "batteries": 4,
            "candidate_mae": 0.0040178805642127596,
            "gain_abs": 8.70230744889483e-05,
            "gain_rel": 0.0211997849763099,
            "points": 360,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.02909582696613619,
            "batteries": 3,
            "candidate_mae": 0.029446439791772826,
            "gain_abs": -0.0003506128256366356,
            "gain_rel": -0.012050278758005536,
            "points": 275,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.0034379012475047174,
            "batteries": 2,
            "candidate_mae": 0.003217189916588563,
            "gain_abs": 0.00022071133091615446,
            "gain_rel": 0.06419943885134868,
            "points": 183,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.007022133610026819,
            "batteries": 4,
            "candidate_mae": 0.006884005625344896,
            "gain_abs": 0.00013812798468192285,
            "gain_rel": 0.019670372617902283,
            "points": 342,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.004476506610130705,
            "batteries": 3,
            "candidate_mae": 0.0043520944132965,
            "gain_abs": 0.00012441219683420515,
            "gain_rel": 0.027792251340062815,
            "points": 272,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.006830089010188655,
            "batteries": 3,
            "candidate_mae": 0.006839928779763684,
            "gain_abs": -9.839769575028905e-06,
            "gain_rel": -0.0014406502697623144,
            "points": 274,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.004542782605372694,
            "batteries": 4,
            "candidate_mae": 0.004084883764907841,
            "gain_abs": 0.0004578988404648531,
            "gain_rel": 0.10079699607973792,
            "points": 353,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.03840749800763725,
            "batteries": 3,
            "candidate_mae": 0.0421243356626334,
            "gain_abs": -0.003716837654996148,
            "gain_rel": -0.09677375116330314,
            "points": 280,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.004211761449578742,
            "batteries": 4,
            "candidate_mae": 0.004012727068319484,
            "gain_abs": 0.00019903438125925751,
            "gain_rel": 0.04725680303645042,
            "points": 360,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.02892953581676094,
            "batteries": 3,
            "candidate_mae": 0.029697513878728862,
            "gain_abs": -0.0007679780619679229,
            "gain_rel": -0.02654650481889096,
            "points": 275,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.003745315362105384,
            "batteries": 4,
            "candidate_mae": 0.0037964995714510363,
            "gain_abs": -5.1184209345652484e-05,
            "gain_rel": -0.013666194805256639,
            "points": 353,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.03876877058364565,
            "batteries": 3,
            "candidate_mae": 0.03867218132850548,
            "gain_abs": 9.658925514016703e-05,
            "gain_rel": 0.002491419090315765,
            "points": 280,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.003998045827824674,
            "batteries": 4,
            "candidate_mae": 0.004023034060106035,
            "gain_abs": -2.4988232281360906e-05,
            "gain_rel": -0.00625011151884593,
            "points": 360,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029262118115511437,
            "batteries": 3,
            "candidate_mae": 0.029195365704816786,
            "gain_abs": 6.675241069465168e-05,
            "gain_rel": 0.0022811886149576837,
            "points": 275,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.00359340932921818,
            "batteries": 2,
            "candidate_mae": 0.003193186146153937,
            "gain_abs": 0.00040022318306424335,
            "gain_rel": 0.11137700896193757,
            "points": 183,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.007443231857551659,
            "batteries": 4,
            "candidate_mae": 0.007374823348129795,
            "gain_abs": 6.84085094218639e-05,
            "gain_rel": 0.009190699783516602,
            "points": 342,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.004691313846578861,
            "batteries": 3,
            "candidate_mae": 0.004433267197109448,
            "gain_abs": 0.00025804664946941277,
            "gain_rel": 0.055005198523989864,
            "points": 272,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.006651475681426034,
            "batteries": 3,
            "candidate_mae": 0.006509076029920472,
            "gain_abs": 0.00014239965150556182,
            "gain_rel": 0.021408730682607298,
            "points": 274,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.0032823931657912546,
            "batteries": 2,
            "candidate_mae": 0.003241193687023189,
            "gain_abs": 4.119947876806557e-05,
            "gain_rel": 0.012551658709700613,
            "points": 183,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.00660103536250198,
            "batteries": 4,
            "candidate_mae": 0.006393187902559996,
            "gain_abs": 0.00020784745994198352,
            "gain_rel": 0.031487099905976486,
            "points": 342,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.00426169937368255,
            "batteries": 3,
            "candidate_mae": 0.004270921629483552,
            "gain_abs": -9.222255801001611e-06,
            "gain_rel": -0.002163985535430348,
            "points": 272,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.0070087023389512745,
            "batteries": 3,
            "candidate_mae": 0.007170781529606895,
            "gain_abs": -0.0001620791906556205,
            "gain_rel": -0.02312542077223852,
            "points": 274,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.625,
        "improved_groups": 5,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 2339,
        "population": "all",
        "positive_split_seed_count": 3,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 8,
        "window": "near"
      },
      "no_stage_route": false,
      "population": "all",
      "scope": "source_validation",
      "source_validation_only": true,
      "status": "COMPLETE",
      "test_results_used": false
    },
    "QSR_PROJECTED_A": {
      "CI_is_gate": false,
      "baseline": "QSR_PROJECTED_A",
      "candidate": "QSR_FULL_A",
      "full": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_PROJECTED_A",
        "baseline_mae": 0.018084605366528887,
        "baseline_model_seed_count": 2,
        "batteries": 26,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.017809796149708512,
            "candidate_mae": 0.017932391514170674,
            "gain_abs": -0.0001225953644621615,
            "gain_rel": -0.006883591672337472
          },
          "42": {
            "baseline_mae": 0.018359414583349266,
            "candidate_mae": 0.018161577353501636,
            "gain_abs": 0.00019783722984762983,
            "gain_rel": 0.0107757918396295
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.02199833038494701,
            "candidate_mae": 0.022041284869227525,
            "gain_abs": -4.295448428051282e-05,
            "gain_rel": -0.0019526247460082543
          },
          "G2": {
            "baseline_mae": 0.014170880348110763,
            "candidate_mae": 0.014052683998444785,
            "gain_abs": 0.0001181963496659777,
            "gain_rel": 0.008340790886836853
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.021511948289000837,
            "candidate_mae": 0.021751799585456196,
            "gain_abs": -0.00023985129645535952,
            "gain_rel": -0.01114967799443794
          },
          "G1/42": {
            "baseline_mae": 0.022484712480893187,
            "candidate_mae": 0.02233077015299885,
            "gain_abs": 0.00015394232789433734,
            "gain_rel": 0.006846533084430267
          },
          "G2/3407": {
            "baseline_mae": 0.014107644010416184,
            "candidate_mae": 0.014112983442885151,
            "gain_abs": -5.339432468966926e-06,
            "gain_rel": -0.0003784779701716764
          },
          "G2/42": {
            "baseline_mae": 0.014234116685805343,
            "candidate_mae": 0.013992384554004419,
            "gain_abs": 0.00024173213180092405,
            "gain_rel": 0.016982587478855365
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.018046984433836157,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 3.76209326927307e-05,
        "gain_rel": 0.0020802739086781393,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008147530469871026,
            "batteries": 4,
            "candidate_mae": 0.008186849964465358,
            "gain_abs": -3.931949459433197e-05,
            "gain_rel": -0.004825940171654785,
            "points": 1513,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.030318964424897968,
            "batteries": 3,
            "candidate_mae": 0.030267658458952296,
            "gain_abs": 5.130596594567216e-05,
            "gain_rel": 0.001692207069695944,
            "points": 7695,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.008970323727062794,
            "batteries": 4,
            "candidate_mae": 0.008987548749601117,
            "gain_abs": -1.7225022538322823e-05,
            "gain_rel": -0.0019202230669062947,
            "points": 3597,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.04055650291795626,
            "batteries": 3,
            "candidate_mae": 0.04072308230389132,
            "gain_abs": -0.00016657938593506172,
            "gain_rel": -0.004107340967539615,
            "points": 4456,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.0045214509424630345,
            "batteries": 2,
            "candidate_mae": 0.004368108890865153,
            "gain_abs": 0.00015334205159788124,
            "gain_rel": 0.03391434598079462,
            "points": 998,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.023229826721644774,
            "batteries": 4,
            "candidate_mae": 0.022830988304687643,
            "gain_abs": 0.0003988384169571306,
            "gain_rel": 0.0171692377104779,
            "points": 1437,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.010410726349975287,
            "batteries": 3,
            "candidate_mae": 0.010439070131993296,
            "gain_abs": -2.8343782018009495e-05,
            "gain_rel": -0.00272255566664441,
            "points": 1668,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.018521517378359963,
            "batteries": 3,
            "candidate_mae": 0.018572568666233046,
            "gain_abs": -5.1051287873082885e-05,
            "gain_rel": -0.0027563231904924714,
            "points": 2402,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008261249758071399,
            "batteries": 4,
            "candidate_mae": 0.008280539871344817,
            "gain_abs": -1.9290113273418355e-05,
            "gain_rel": -0.0023350115101618304,
            "points": 1513,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.03268093708151864,
            "batteries": 3,
            "candidate_mae": 0.03224277843432805,
            "gain_abs": 0.00043815864719058684,
            "gain_rel": 0.013407162900428869,
            "points": 7695,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.009224065097763601,
            "batteries": 4,
            "candidate_mae": 0.009266053165072945,
            "gain_abs": -4.198806730934361e-05,
            "gain_rel": -0.0045520133329852285,
            "points": 3597,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.039772597986219106,
            "batteries": 3,
            "candidate_mae": 0.03953370914124959,
            "gain_abs": 0.00023888884496951757,
            "gain_rel": 0.006006367626582771,
            "points": 4456,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008033811181670653,
            "batteries": 4,
            "candidate_mae": 0.008093160057585898,
            "gain_abs": -5.934887591524558e-05,
            "gain_rel": -0.007387387452004296,
            "points": 1513,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.027956991768277293,
            "batteries": 3,
            "candidate_mae": 0.028292538483576542,
            "gain_abs": -0.00033554671529924945,
            "gain_rel": -0.012002246811117683,
            "points": 7695,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.008716582356361989,
            "batteries": 4,
            "candidate_mae": 0.00870904433412929,
            "gain_abs": 7.538022232699698e-06,
            "gain_rel": 0.0008647910298464521,
            "points": 3597,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.041340407849693415,
            "batteries": 3,
            "candidate_mae": 0.041912455466533056,
            "gain_abs": -0.000572047616839641,
            "gain_rel": -0.01383749330484371,
            "points": 4456,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.004494551919140267,
            "batteries": 2,
            "candidate_mae": 0.004176972364199685,
            "gain_abs": 0.00031757955494058146,
            "gain_rel": 0.07065877993046506,
            "points": 998,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.023705719649679234,
            "batteries": 4,
            "candidate_mae": 0.022900619222655696,
            "gain_abs": 0.0008051004270235376,
            "gain_rel": 0.03396228585004934,
            "points": 1437,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.010838823156840866,
            "batteries": 3,
            "candidate_mae": 0.010884224230092054,
            "gain_abs": -4.540107325118857e-05,
            "gain_rel": -0.004188745640944785,
            "points": 1668,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.017897372017561006,
            "batteries": 3,
            "candidate_mae": 0.018007722399070236,
            "gain_abs": -0.0001103503815092291,
            "gain_rel": -0.006165731002347867,
            "points": 2402,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.004548349965785801,
            "batteries": 2,
            "candidate_mae": 0.004559245417530621,
            "gain_abs": -1.0895451744819852e-05,
            "gain_rel": -0.0023954734852812687,
            "points": 998,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.02275393379361031,
            "batteries": 4,
            "candidate_mae": 0.02276135738671959,
            "gain_abs": -7.423593109279897e-06,
            "gain_rel": -0.00032625537090050634,
            "points": 1437,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.009982629543109708,
            "batteries": 3,
            "candidate_mae": 0.009993916033894537,
            "gain_abs": -1.1286490784828684e-05,
            "gain_rel": -0.0011306130049290408,
            "points": 1668,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.01914566273915892,
            "batteries": 3,
            "candidate_mae": 0.019137414933395856,
            "gain_abs": 8.247805763063332e-06,
            "gain_rel": 0.0004307923875726677,
            "points": 2402,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.375,
        "improved_groups": 3,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 23766,
        "population": "all",
        "positive_split_seed_count": 2,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 8,
        "window": "full"
      },
      "individual_cell_errors_reconstructed": false,
      "issues": [],
      "near": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_PROJECTED_A",
        "baseline_mae": 0.012477370244619715,
        "baseline_model_seed_count": 2,
        "batteries": 26,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.01207668039579746,
            "candidate_mae": 0.012095395676694121,
            "gain_abs": -1.8715280896660844e-05,
            "gain_rel": -0.0015497040811954862
          },
          "42": {
            "baseline_mae": 0.01287806009344197,
            "candidate_mae": 0.012678726636987905,
            "gain_abs": 0.00019933345645406497,
            "gain_rel": 0.015478531316651773
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.019468353866690057,
            "candidate_mae": 0.019450817629933614,
            "gain_abs": 1.7536236756442863e-05,
            "gain_rel": 0.0009007560103192389
          },
          "G2": {
            "baseline_mae": 0.005486386622549374,
            "candidate_mae": 0.00532330468374841,
            "gain_abs": 0.00016308193880096387,
            "gain_rel": 0.02972483530976243
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.018909612727552823,
            "candidate_mae": 0.018921770166219834,
            "gain_abs": -1.2157438667011189e-05,
            "gain_rel": -0.0006429237257353676
          },
          "G1/42": {
            "baseline_mae": 0.020027095005827292,
            "candidate_mae": 0.019979865093647395,
            "gain_abs": 4.7229912179896916e-05,
            "gain_rel": 0.002358300700433808
          },
          "G2/3407": {
            "baseline_mae": 0.005243748064042099,
            "candidate_mae": 0.005269021187168408,
            "gain_abs": -2.5273123126308764e-05,
            "gain_rel": -0.004819667691438857
          },
          "G2/42": {
            "baseline_mae": 0.005729025181056649,
            "candidate_mae": 0.005377588180328413,
            "gain_abs": 0.0003514370007282365,
            "gain_rel": 0.06134324594876684
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.012387061156841012,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 9.030908777870293e-05,
        "gain_rel": 0.007237830248536908,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.004002686252668336,
            "batteries": 4,
            "candidate_mae": 0.0039406916681794385,
            "gain_abs": 6.19945844888975e-05,
            "gain_rel": 0.015488244787502306,
            "points": 353,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.040433770641029654,
            "batteries": 3,
            "candidate_mae": 0.04039825849556944,
            "gain_abs": 3.551214546021475e-05,
            "gain_rel": 0.0008782793416792856,
            "points": 280,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.004002899791471441,
            "batteries": 4,
            "candidate_mae": 0.0040178805642127596,
            "gain_abs": -1.4980772741318357e-05,
            "gain_rel": -0.003742480082373363,
            "points": 360,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029434058781590805,
            "batteries": 3,
            "candidate_mae": 0.029446439791772826,
            "gain_abs": -1.2381010182020702e-05,
            "gain_rel": -0.000420635505075646,
            "points": 275,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.003266411092991614,
            "batteries": 2,
            "candidate_mae": 0.003217189916588563,
            "gain_abs": 4.922117640305092e-05,
            "gain_rel": 0.015068886004171212,
            "points": 183,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.007516396148281592,
            "batteries": 4,
            "candidate_mae": 0.006884005625344896,
            "gain_abs": 0.0006323905229366957,
            "gain_rel": 0.084134804826815,
            "points": 342,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.004353193076641814,
            "batteries": 3,
            "candidate_mae": 0.0043520944132965,
            "gain_abs": 1.0986633453141659e-06,
            "gain_rel": 0.00025238102835578987,
            "points": 272,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.006809546172282477,
            "batteries": 3,
            "candidate_mae": 0.006839928779763684,
            "gain_abs": -3.0382607481206636e-05,
            "gain_rel": -0.004461766865591684,
            "points": 274,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.004124077344055401,
            "batteries": 4,
            "candidate_mae": 0.004084883764907841,
            "gain_abs": 3.919357914755964e-05,
            "gain_rel": 0.009503599442443708,
            "points": 353,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.04233459520036522,
            "batteries": 3,
            "candidate_mae": 0.0421243356626334,
            "gain_abs": 0.0002102595377318217,
            "gain_rel": 0.004966612689614375,
            "points": 280,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.0039980585516878765,
            "batteries": 4,
            "candidate_mae": 0.004012727068319484,
            "gain_abs": -1.4668516631607953e-05,
            "gain_rel": -0.003668909907638868,
            "points": 360,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029651648927200666,
            "batteries": 3,
            "candidate_mae": 0.029697513878728862,
            "gain_abs": -4.586495152819614e-05,
            "gain_rel": -0.0015467926131461226,
            "points": 275,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.0038812951612812716,
            "batteries": 4,
            "candidate_mae": 0.0037964995714510363,
            "gain_abs": 8.479558983023536e-05,
            "gain_rel": 0.02184724075513059,
            "points": 353,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "584101e66b5d251a",
            "baseline_mae": 0.03853294608169408,
            "batteries": 3,
            "candidate_mae": 0.03867218132850548,
            "gain_abs": -0.00013923524681139915,
            "gain_rel": -0.003613407771007312,
            "points": 280,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "edffbc3afa3a0caa",
            "baseline_mae": 0.004007741031255005,
            "batteries": 4,
            "candidate_mae": 0.004023034060106035,
            "gain_abs": -1.529302885102963e-05,
            "gain_rel": -0.0038158725156552066,
            "points": 360,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.02921646863598094,
            "batteries": 3,
            "candidate_mae": 0.029195365704816786,
            "gain_abs": 2.1102931164154737e-05,
            "gain_rel": 0.0007222957513135539,
            "points": 275,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.003307935024493997,
            "batteries": 2,
            "candidate_mae": 0.003193186146153937,
            "gain_abs": 0.00011474887834005999,
            "gain_rel": 0.03468897589897877,
            "points": 183,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.008724546396085147,
            "batteries": 4,
            "candidate_mae": 0.007374823348129795,
            "gain_abs": 0.001349723047955352,
            "gain_rel": 0.1547040942507906,
            "points": 342,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.0044321768503112246,
            "batteries": 3,
            "candidate_mae": 0.004433267197109448,
            "gain_abs": -1.090346798223417e-06,
            "gain_rel": -0.00024600706042378557,
            "points": 272,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.0064514424533362305,
            "batteries": 3,
            "candidate_mae": 0.006509076029920472,
            "gain_abs": -5.76335765842418e-05,
            "gain_rel": -0.008933440389666312,
            "points": 274,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "877bc92395d58085",
            "baseline_mae": 0.003224887161489231,
            "batteries": 2,
            "candidate_mae": 0.003241193687023189,
            "gain_abs": -1.630652553395815e-05,
            "gain_rel": -0.005056463906299254,
            "points": 183,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4ced1ba10056afee",
            "baseline_mae": 0.006308245900478037,
            "batteries": 4,
            "candidate_mae": 0.006393187902559996,
            "gain_abs": -8.494200208195891e-05,
            "gain_rel": -0.013465233191927732,
            "points": 342,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "327bf641296e66e4",
            "baseline_mae": 0.004274209302972405,
            "batteries": 3,
            "candidate_mae": 0.004270921629483552,
            "gain_abs": 3.2876734888534834e-06,
            "gain_rel": 0.0007691886980282279,
            "points": 272,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "4bfc87f59553beb6",
            "baseline_mae": 0.0071676498912287235,
            "batteries": 3,
            "candidate_mae": 0.007170781529606895,
            "gain_abs": -3.1316383781714724e-06,
            "gain_rel": -0.00043691285507733237,
            "points": 274,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.625,
        "improved_groups": 5,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 2339,
        "population": "all",
        "positive_split_seed_count": 2,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 8,
        "window": "near"
      },
      "no_stage_route": false,
      "population": "all",
      "scope": "source_validation",
      "source_validation_only": true,
      "status": "COMPLETE",
      "test_results_used": false
    }
  },
  "gates": {
    "QSR_BYPASS_A": {
      "complete_matched_support": true,
      "full_positive_at_least_3_of_4_split_seed": false,
      "full_positive_each_G": true,
      "near_worsening_at_most_5_percent_each_G": true
    },
    "QSR_PROJECTED_A": {
      "complete_matched_support": true,
      "full_absolute_gain_at_least_0_0005": false,
      "full_positive_at_least_3_of_4_split_seed": false,
      "full_positive_each_G": false,
      "full_relative_gain_at_least_2_percent": false,
      "near_worsening_at_most_5_percent_each_G": true
    }
  },
  "input_budget": "A",
  "lock_sha256": "6253ab03e55e403a93cbf05144ee7ddfd4e61c8ea3fb9b8e4705a1f186c74dba",
  "new_neural_units_authorized": 0,
  "paired_source_validation_support": {
    "P1": {
      "G1": "5a7ae9329f26fd78428285a8e4ee72da5ad7efbee41cc6cf7ba6eb5d0c8bd336",
      "G2": "73efa521380a7fe3ba89fd55a87bb1b00a668f3564275c4ac7556aecf043c442"
    }
  },
  "population": "all",
  "protocol_group_fraction_is_P2_gate": false,
  "reference_inventory_sha256": "692f7d0c07bb38714fcd452801c309e0873b16348363e8203507dea44eb812f2",
  "selected_engineering_sha256": {
    "P1": "60d008c6ff774285f6ce3c71c8f427db2f5820f76fcafa19c0fdf249bcc3ce6e"
  },
  "selected_units": [],
  "selected_units_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
  "source_evidence_sha256": {
    "P1": "343354a1bfea61ae0d7accf7a68bd11130c411d46ca0d0a5ed521381628d4e7b"
  },
  "source_selection_sha256": {
    "P1": "eeb41117f84c01f92ba7e7bf8ac60e3a2175623e6f5c1ac1edc869edf37b9961"
  },
  "source_validation_inputs": {
    "P1": [
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G1__QSR_FULL_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "807ce717deef2ac143e46cc18f23fe0109c648174ccd7b63e956c2400e305de6",
        "sha256": "643f6647b851b11d57f2b699d6dfc5b171e993b737d6ce9531fa4fd67ccfd16b",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G1__QSR_FULL_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "f18af106a3715a9a746f7b251b0b964194ee4e9346bcc6aa4fb9a7854d28a720",
        "sha256": "5576a9407fb10f09861e4cfa9b48db157b5bc50aa77cbe79ca888092f3e55db6",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G1__QSR_PROJECTED_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "41401640b6869a9af09a3919a0c03960ee2e2034a4b14d60b829b414f3a347fc",
        "sha256": "e72e6e2835126fc42cf55dfd74e9e41580952f932b91ac129266d9bc537eb0c9",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G1__QSR_PROJECTED_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "91887d532c2c38a4b02c25dcea5a18bce8ce06b36928e0d48fbde2c901477e31",
        "sha256": "2d0e4fa40e4899dcb5b17adc4b88813354c3a1ec1238ea2e1f03e1133792b9c1",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G1__QSR_BYPASS_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "8b733930fed4e0f501f91adb284b4e5603b9dee665889c4ec093d7214f94cae6",
        "sha256": "1ded50e09d6ec26d88ba04f4a25d665e5a2f17b144ce340075e158e116451b74",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G1__QSR_BYPASS_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "c0b078933f95fdf6eaf5d41942c2f859c9e4b27d07735a38e9da29bfd45ffebd",
        "sha256": "a0c127a5cbd9e9cd9fc710095c9248b2bbda4b87093611df7a4a597f0ca5aa32",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G2__QSR_FULL_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "05243e4d392897c9447ca5028c5d2fd733e809ed9a6d1560c79f51fa630976ef",
        "sha256": "260d9d100e06b13199ac6dfbb938de9ba8eea4c810095b05c4f64e4c0256e654",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G2__QSR_FULL_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "28f8d8c3b30271eafce4268da50594365fe75515d94172cbfb73c64cad30b35f",
        "sha256": "9ce1e9cb51d95c9c3def56b241b44358fa799b976b3b9ecb81659ce63131d987",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G2__QSR_PROJECTED_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "1292be3e0e4025d305533c5b66c98f4c7735e356680c7189660b15901622d521",
        "sha256": "e864f4845e1ba3d8b8722ee8c581eb19f2b9386d26d6bdd95936f5742ba41f2c",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G2__QSR_PROJECTED_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "8ea3f118b62fcd9ab95f16265a62a8a8a8d094f8c11b742e64b4b54b1e25f7d0",
        "sha256": "28bc11abb53b9669e669d35674ce897d0c175b233aaad74a3f0272e378a7b80c",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G2__QSR_BYPASS_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "440284e55b10749ccff063c393ee3bca3164c5c2bdeac80bce86a2706c600fa7",
        "sha256": "14e15819c94804067ea002dd9da6c59b20e84613fc4e6945d9915ffe6a21aeac",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G2__QSR_BYPASS_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "3d9002fe0a770d0c0c1c9cbdb357a1be355027d988ad2371c8dc2c21551de76b",
        "sha256": "9ef4b344e70442cd0cf5d0a099a1324e1bf93cb6cb38241b7e2bf5d408e200bc",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G1__HierMamba_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "44e436db50dc00078f0702c13a7577ed0fe06409d85ab93cf5f62c830ec93a8c",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G1__HierMamba_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "ed01baf1186b62fa74c3cd72c4ae2bc4d4c216658d9227f53dee964622b2dfca",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G1__HierGRU_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "3a92e83865345eecbe2620441dc04cc85671183f62c393a23d5eb8f4271de1a5",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G1__HierGRU_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "94f34facb9af92836aa7c387f0c8121552bf5a985268e2fd245e8424519d52c0",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G1__Mamba_SSMCarry_A__seed42/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "70a16d102e075118c639114603bfc1e547a42f3aeb7282b6d1082da810867a3b",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G1__Mamba_SSMCarry_A__seed3407/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "e53cac15968271c9305067f41dd6de3e8d3dde82ade8ecd72c9786ac022e3f1d",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G2__HierMamba_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "49754160f0d92611d2e4def3ca25208d0f7395726a1e8e97ab5c181dda9e2084",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G2__HierMamba_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "14e03bbc05c7fdea4d03c9271b78b53c7ece243bb41a36bcba94cbdbe5efe88e",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G2__HierGRU_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "9304313d64a2360658c2c054d43c6f0856e4a13b4f6a3eb664bdf7219823994f",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G2__HierGRU_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "d73a262c951ebd6b8dd176f7d613444bace29df7d3b71e3107c8d87c08340e3e",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G2__Mamba_SSMCarry_A__seed42/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "7479d287b1471cbf73eec1b98b0dc68f0f53532d9d3978f9f4e360b8557c9c08",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G2__Mamba_SSMCarry_A__seed3407/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "5233d41159f7c8f0e36d6f9f963ca56d83072ed54ddc29091534373fd406cdc0",
        "source": "ISU_ILCC",
        "split": "G2"
      }
    ]
  },
  "source_validation_only": true,
  "status": "NOT_APPROVED",
  "test_results_used": false,
  "unit_roster_added_by_driver": true,
  "upstream_gate_sha256": {}
}
~~~

### P3 source-validation gate：NOT_APPROVED

| 条件 | 结果 |
| --- | --- |
| A | {"HierGRU_Flow_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": false}, "HierMamba_Flow_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": false}, "Mamba_SSMCarry_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": true, "full_positive_each_G": true, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": true}, "QSR_BYPASS_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": true, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": true}, "QSR_PROJECTED_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": false}, "Ridge_RAW_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": true, "full_positive_at_least_3_of_4_split_seed": true, "full_positive_each_G": true, "full_relative_gain_at_least_2_percent": true, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": true}, "Ridge_S_A": {"complete_matched_support": true, "full_absolute_gain_at_least_0_0005": true, "full_positive_at_least_3_of_4_split_seed": true, "full_positive_each_G": true, "full_relative_gain_at_least_2_percent": true, "near_worsening_at_most_5_percent_each_G": true, "protocol_group_improvement_at_least_0_60": true}} |
| B | {"HierGRU_Flow_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}, "HierMamba_Flow_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}, "QSR_BYPASS_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}, "QSR_PROJECTED_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}, "Ridge_RAW_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}, "Ridge_S_B": {"complete_matched_support": false, "full_absolute_gain_at_least_0_0005": false, "full_positive_at_least_3_of_4_split_seed": false, "full_positive_each_G": false, "full_relative_gain_at_least_2_percent": false, "near_worsening_at_most_5_percent_each_G": false, "protocol_group_improvement_at_least_0_60": false}} |

仅源验证的比较/授权凭证：

~~~json
{
  "CI_is_gate": false,
  "budget": null,
  "budget_decisions": {
    "A": {
      "pass": false,
      "source_rows_available": true,
      "status": "NOT_APPROVED"
    },
    "B": {
      "pass": false,
      "source_rows_available": false,
      "status": "NOT_APPROVED"
    }
  },
  "budget_priority": "A_then_B",
  "comparisons": {
    "A": {
      "HierGRU_Flow_A": {
        "CI_is_gate": false,
        "baseline": "HierGRU_Flow_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierGRU_Flow_A",
          "baseline_mae": 0.017680964366383917,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.018627224559489664,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": 0.0006948330453189905,
              "gain_rel": 0.03730201690004359
            },
            "42": {
              "baseline_mae": 0.016734704173278166,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": -0.0014268731802234702,
              "gain_rel": -0.08526432050719422
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.02175310351229165,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": -0.00028818135693587515,
              "gain_rel": -0.013247827224884831
            },
            "G2": {
              "baseline_mae": 0.01360882522047618,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": -0.00044385877796860457,
              "gain_rel": -0.03261551021323747
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.023594012108248682,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": 0.0018422125227924857,
              "gain_rel": 0.07807966336291026
            },
            "G1/42": {
              "baseline_mae": 0.019912194916334613,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": -0.002418575236664236,
              "gain_rel": -0.12146201093482673
            },
            "G2/3407": {
              "baseline_mae": 0.013660437010730647,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": -0.00045254643215450474,
              "gain_rel": -0.03312825437422076
            },
            "G2/42": {
              "baseline_mae": 0.013557213430221714,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": -0.0004351711237827044,
              "gain_rel": -0.032098862057642445
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.00036602006745223986,
          "gain_rel": -0.020701363334464866,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.010712320843355804,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": 0.0025254708788904467,
              "gain_rel": 0.23575384977913927,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.02566802307977556,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": -0.004599635379176736,
              "gain_rel": -0.17919710313806356,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.01214310346752104,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": 0.003155554717919923,
              "gain_rel": 0.25986394057829065,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03848896665851419,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": -0.0022341156453771355,
              "gain_rel": -0.05804561253095955,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004233722659225928,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": -0.0001343862316392254,
              "gain_rel": -0.031741859931797206,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.021317813111576763,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": -0.00151317519311088,
              "gain_rel": -0.07098172712139696,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010864016971104156,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": 0.0004249468391108596,
              "gain_rel": 0.03911507504462877,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.018019748139997877,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": -0.000552820526235169,
              "gain_rel": -0.03067859339321677,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0071321974931195,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": -0.0011483423782253175,
              "gain_rel": -0.1610082137143755,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.026091455358937744,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": -0.006151323075390309,
              "gain_rel": -0.23576005978842976,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.009650963480485197,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": 0.00038491031541225233,
              "gain_rel": 0.03988309728770222,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03677416333279602,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": -0.00275954580845357,
              "gain_rel": -0.07504034241324385,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.014292444193592109,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": 0.006199284136006211,
              "gain_rel": 0.4337455547866057,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.02524459080061338,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": -0.003047947682963164,
              "gain_rel": -0.12073666422389016,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.014635243454556883,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 0.005926199120427593,
              "gain_rel": 0.4049265827950672,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.040203769984232356,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": -0.0017086854823007008,
              "gain_rel": -0.04250062824881437,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0038427749978128395,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": -0.00033419736638684583,
              "gain_rel": -0.08696771644893551,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.021643961496995337,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": -0.0012566577256603595,
              "gain_rel": -0.05806043065798336,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.01100699515815654,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": 0.00012277092806448585,
              "gain_rel": 0.01115390043335384,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.017735122067922143,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": -0.0002726003311480929,
              "gain_rel": -0.015370648710738247,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004624670320639015,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": 6.542490310839418e-05,
              "gain_rel": 0.014146933418456967,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.02099166472615819,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": -0.0017696926605614005,
              "gain_rel": -0.08430454104748283,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010721038784051772,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": 0.0007271227501572351,
              "gain_rel": 0.06782204269598172,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01830437421207361,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": -0.0008330407213222452,
              "gain_rel": -0.04551047261548933,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.375,
          "improved_groups": 3,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierGRU_Flow_A",
          "baseline_mae": 0.012136221561914032,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.011945251240444292,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": -0.0001501444362498293,
              "gain_rel": -0.012569382864168609
            },
            "42": {
              "baseline_mae": 0.012327191883383768,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": -0.00035153475360413626,
              "gain_rel": -0.028517018062968715
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.019166756498096564,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": -0.00028406113183705034,
              "gain_rel": -0.014820511329877866
            },
            "G2": {
              "baseline_mae": 0.005105686625731499,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": -0.00021761805801691174,
              "gain_rel": -0.042622682112953475
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018956093637131504,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 3.432347091167007e-05,
              "gain_rel": 0.0018106827054513329
            },
            "G1/42": {
              "baseline_mae": 0.01937741935906162,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": -0.0006024457345857742,
              "gain_rel": -0.031090091173778908
            },
            "G2/3407": {
              "baseline_mae": 0.00493440884375708,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": -0.0003346123434113278,
              "gain_rel": -0.06781204274037263
            },
            "G2/42": {
              "baseline_mae": 0.005276964407705917,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": -0.0001006237726224957,
              "gain_rel": -0.01906849560621547
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.00025083959492698017,
          "gain_rel": -0.02066867300067812,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0033686051155345734,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": -0.0005720865526448651,
              "gain_rel": -0.1698289152405087,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.040105408789083086,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": -0.00029284970648635333,
              "gain_rel": -0.007302000286955525,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.0037722239457872184,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": -0.00024565661842554116,
              "gain_rel": -0.0651224905933509,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029420788141981374,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": -2.5651649791451347e-05,
              "gain_rel": -0.0008718886002529709,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0030487327822374,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": -0.0001684571343511629,
              "gain_rel": -0.05525480466265587,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006255197168703874,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": -0.0006288084566410217,
              "gain_rel": -0.10052576116818324,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.0043360171450546655,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": -1.6077268241834752e-05,
              "gain_rel": -0.0037078424055982514,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006782799406930055,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": -5.7129372833628934e-05,
              "gain_rel": -0.008422683527285103,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0035258705649281958,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": -0.0005590131999796454,
              "gain_rel": -0.158546149010728,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.04058023407858661,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": -0.0015441015840467892,
              "gain_rel": -0.03805058347018213,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.0038248783348551734,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": -0.000187848733464311,
              "gain_rel": -0.049112342150204304,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029578694457876507,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": -0.00011881942085235561,
              "gain_rel": -0.004017061030924413,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0032113396661409507,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": -0.0005851599053100856,
              "gain_rel": -0.18221675878131854,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03963058349957956,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": 0.0009584021710740825,
              "gain_rel": 0.02418339793266607,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.003719569556719264,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": -0.0003034645033867709,
              "gain_rel": -0.08158591975745515,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029262881826086242,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 6.751612126945639e-05,
              "gain_rel": 0.0023072273493333624,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.002985546452163283,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": -0.00020763969399065392,
              "gain_rel": -0.06954830457928439,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.007152016231811443,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": -0.00022280711631835187,
              "gain_rel": -0.031153049587237847,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004358326652189244,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": -7.494054492020435e-05,
              "gain_rel": -0.017194797659913982,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006611968294659698,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": 0.0001028922647392256,
              "gain_rel": 0.015561518167340397,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0031119191123115167,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": -0.00012927457471167232,
              "gain_rel": -0.04154175286890663,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.0053583781055963065,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": -0.0010348097969636897,
              "gain_rel": -0.1931199658872395,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004313707637920087,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 4.278600843653571e-05,
              "gain_rel": 0.009918615731029368,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0069536305192004115,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": -0.00021715101040648346,
              "gain_rel": -0.031228436685970678,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.0,
          "improved_groups": 0,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "HierMamba_Flow_A": {
        "CI_is_gate": false,
        "baseline": "HierMamba_Flow_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierMamba_Flow_A",
          "baseline_mae": 0.017483660092415726,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.017879056418104177,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": -5.333509606649661e-05,
              "gain_rel": -0.002983104634788778
            },
            "42": {
              "baseline_mae": 0.017088263766727278,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": -0.0010733135867743576,
              "gain_rel": -0.06280998476066461
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.02134678024373115,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": -0.0006945046254963755,
              "gain_rel": -0.03253439711126125
            },
            "G2": {
              "baseline_mae": 0.013620539941100306,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": -0.00043214405734447875,
              "gain_rel": -0.03172738079497669
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.02199667440172869,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": 0.00024487481627249313,
              "gain_rel": 0.011132356273512362
            },
            "G1/42": {
              "baseline_mae": 0.020696886085733612,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": -0.0016338840672652372,
              "gain_rel": -0.07894347296965969
            },
            "G2/3407": {
              "baseline_mae": 0.013761438434479665,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": -0.00035154500840548636,
              "gain_rel": -0.025545658622770175
            },
            "G2/42": {
              "baseline_mae": 0.013479641447720948,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": -0.0005127431062834711,
              "gain_rel": -0.038038334199917645
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.0005633243414204306,
          "gain_rel": -0.03222004651444787,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.007813660566085847,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": -0.00037318939837951114,
              "gain_rel": -0.04776114795660436,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.027387328676776894,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": -0.0028803297821754018,
              "gain_rel": -0.10517016157978852,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.01034010901255071,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": 0.0013525602629495936,
              "gain_rel": 0.1308071569949476,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.039846022719511154,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": -0.0008770595843801687,
              "gain_rel": -0.02201122030557656,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004257722775035722,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": -0.00011038611582943163,
              "gain_rel": -0.02592609281108151,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.021017013877170358,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": -0.001813974427517285,
              "gain_rel": -0.08630980776425651,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010808110225484245,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": 0.00036904009349094866,
              "gain_rel": 0.034144738144953016,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0183993128867109,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": -0.00017325577952214538,
              "gain_rel": -0.009416426612717762,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.007182371879282966,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": -0.0010981679920618517,
              "gain_rel": -0.1528976792791025,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.026922844609788315,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": -0.0053199338245397375,
              "gain_rel": -0.1975992470946244,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.008800028485017979,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": -0.0004660246800549661,
              "gain_rel": -0.052957178587361584,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.039882299368845193,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.0003485902275956049,
              "gain_rel": 0.008740474674534756,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008444949252888728,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": 0.0003517891953028294,
              "gain_rel": 0.04165675657346246,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.02785181274376547,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": -0.00044072573981107296,
              "gain_rel": -0.01582395170704743,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.011880189540083443,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 0.0031711452059541533,
              "gain_rel": 0.2669271559392882,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.039809746070177114,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": -0.0021027093963559423,
              "gain_rel": -0.05281896027794953,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0039357206589748315,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": -0.00024125170522485383,
              "gain_rel": -0.06129797466055291,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.021024990427136826,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": -0.0018756287955188702,
              "gain_rel": -0.08920949581494257,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010968110071412572,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": 8.388584132051728e-05,
              "gain_rel": 0.007648158230938843,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.017989744633359558,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": -1.7977765710677773e-05,
              "gain_rel": -0.000999334124918062,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004579724891096612,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": 2.0479473565990572e-05,
              "gain_rel": 0.004471769386367393,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.021009037327203887,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": -0.001752320059515703,
              "gain_rel": -0.08340791785098518,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010648110379555917,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": 0.00065419434566138,
              "gain_rel": 0.061437599944250715,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.018808881140062243,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": -0.000328533793333613,
              "gain_rel": -0.017466950367071424,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.25,
          "improved_groups": 2,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierMamba_Flow_A",
          "baseline_mae": 0.012264909989542693,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.012208756899051258,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": 0.00011336122235713723,
              "gain_rel": 0.00928523872614308
            },
            "42": {
              "baseline_mae": 0.012321063080034129,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": -0.0003576635569537759,
              "gain_rel": -0.029028628019392072
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.019349526574389406,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": -0.000101291055544208,
              "gain_rel": -0.005234807950199388
            },
            "G2": {
              "baseline_mae": 0.005180293404695981,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": -0.00014301127905242978,
              "gain_rel": -0.027606791330156866
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.019191214748439562,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 0.0002694445822197279,
              "gain_rel": 0.014039996204077518
            },
            "G1/42": {
              "baseline_mae": 0.01950783840033925,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": -0.0004720266933081439,
              "gain_rel": -0.024196770734984926
            },
            "G2/3407": {
              "baseline_mae": 0.005226299049662954,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": -4.272213750545432e-05,
              "gain_rel": -0.008174453298498004
            },
            "G2/42": {
              "baseline_mae": 0.0051342877597290075,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": -0.00024330042059940524,
              "gain_rel": -0.047387375228116715
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.00012215116729831846,
          "gain_rel": -0.009959401854760205,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003357454542025522,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": -0.0005832371261539166,
              "gain_rel": -0.17371407977486866,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.040662038529133034,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": 0.00026378003356359453,
              "gain_rel": 0.006487132546849679,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.00391424675293077,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": -0.00010363381128198918,
              "gain_rel": -0.02647605473630244,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029464366473468298,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": 1.7926681695472346e-05,
              "gain_rel": 0.0006084190444622232,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003049462522734612,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": -0.00016772739385395108,
              "gain_rel": -0.055002280763739704,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006450837417690969,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": -0.0004331682076539273,
              "gain_rel": -0.06714914353072889,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004318659594485177,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": -3.343481881132315e-05,
              "gain_rel": -0.007741943554434945,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006902214083873164,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": 6.228530410948025e-05,
              "gain_rel": 0.009023960044213663,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0035442073776057723,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": -0.0005406763873020688,
              "gain_rel": -0.1525521307580239,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.04088508738996156,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": -0.0012392482726718418,
              "gain_rel": -0.030310520333536383,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.00409887830248261,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": 8.615123416312598e-05,
              "gain_rel": 0.02101824640925442,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02950318053130706,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": -0.00019433334742180106,
              "gain_rel": -0.006586860939131149,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003170701706445272,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": -0.0006257978650057645,
              "gain_rel": -0.19736888643093367,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.04043898966830451,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": 0.0017668083397990308,
              "gain_rel": 0.04369071419170072,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.003729615203378931,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": -0.0002934188567271039,
              "gain_rel": -0.07867268893082438,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029425552415629535,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 0.00023018671081274922,
              "gain_rel": 0.007822681034544804,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0029880342698125413,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": -0.0002051518763413955,
              "gain_rel": -0.06865780570658113,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006438159742681863,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": -0.0009366636054479321,
              "gain_rel": -0.14548623253913828,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004324772996749211,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": -0.00010849420036023686,
              "gain_rel": -0.02508668095222301,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006786184029672415,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": 0.0002771079997519431,
              "gain_rel": 0.040834141623671785,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003110890775656682,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": -0.0001303029113665071,
              "gain_rel": -0.04188604511162926,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006463515092700075,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": 7.03271901400784e-05,
              "gain_rel": 0.010880641436036294,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004312546192221144,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 4.162456273759229e-05,
              "gain_rel": 0.009651969134307145,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.007018244138073913,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": -0.00015253739153298172,
              "gain_rel": -0.0217344094237856,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.375,
          "improved_groups": 3,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "Mamba_SSMCarry_A": {
        "CI_is_gate": false,
        "baseline": "Mamba_SSMCarry_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Mamba_SSMCarry_A",
          "baseline_mae": 0.018213581362875104,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.01804074444727994,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": 0.000108352933109266,
              "gain_rel": 0.006006012303200864
            },
            "42": {
              "baseline_mae": 0.018386418278470276,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": 0.00022484092496864033,
              "gain_rel": 0.012228641900957926
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.022293635897560227,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": 0.0002523510283327021,
              "gain_rel": 0.011319420012610815
            },
            "G2": {
              "baseline_mae": 0.014133526828189986,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": 8.084282974520074e-05,
              "gain_rel": 0.005719933228835418
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.021867158110131395,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": 0.00011535852467519855,
              "gain_rel": 0.0052754237242081834
            },
            "G1/42": {
              "baseline_mae": 0.02272011368498906,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": 0.00038934353199020916,
              "gain_rel": 0.01713651337261769
            },
            "G2/3407": {
              "baseline_mae": 0.014214330784428481,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": 0.00010134734154332997,
              "gain_rel": 0.007129941119307142
            },
            "G2/42": {
              "baseline_mae": 0.014052722871951492,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": 6.033831794707324e-05,
              "gain_rel": 0.00429371008713944
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.00016659692903894796,
          "gain_rel": 0.009146851776143482,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008389758780259382,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": 0.00020290881579402426,
              "gain_rel": 0.024185297945807094,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.031565760395755024,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": 0.0012981019368027286,
              "gain_rel": 0.04112373408806898,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.008932374869639454,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": -5.517387996166294e-05,
              "gain_rel": -0.006176843310640183,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04028664954458705,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": -0.0004364327593042727,
              "gain_rel": -0.010833185788290806,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004463242804451484,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": 9.513391358633057e-05,
              "gain_rel": 0.02131497607332662,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.022968042155644474,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": 0.00013705385095683087,
              "gain_rel": 0.005967154275844509,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.01021275251732179,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": -0.0002263176146715066,
              "gain_rel": -0.022160295599805303,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.018890069835342197,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": 0.0003175011691091516,
              "gain_rel": 0.01680783458593286,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008701993805802414,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": 0.0004214539344575968,
              "gain_rel": 0.048431881688605086,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03329972472982725,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": 0.0010569462954991976,
              "gain_rel": 0.03174039137183825,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.009094755596094548,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": -0.00017129756897839646,
              "gain_rel": -0.018834763306004036,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03978398060823202,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.00025027146698242825,
              "gain_rel": 0.006290759827352284,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008077523754716348,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": -1.5636302869550048e-05,
              "gain_rel": -0.0019357792492309589,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.029831796061682795,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": 0.0015392575781062526,
              "gain_rel": 0.05159788485157082,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.00876999414318436,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 6.094980905507058e-05,
              "gain_rel": 0.006949811831110286,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.040789318480942076,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": -0.0011231369855909806,
              "gain_rel": -0.027535076030155838,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004371156101924215,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": 0.00019418373772452958,
              "gain_rel": 0.044423885397057425,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.02311733863748136,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": 0.00021671941482566404,
              "gain_rel": 0.009374756247861741,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010456068288970772,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": -0.00042815594112128284,
              "gain_rel": -0.040948081945190486,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01826632845942962,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": 0.00025860606035938566,
              "gain_rel": 0.01415752820462864,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004555329506978753,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": -3.915910551868448e-06,
              "gain_rel": -0.0008596327764806659,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.022818745673807588,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": 5.73882870879977e-05,
              "gain_rel": 0.0025149623869935426,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.009969436745672808,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": -2.4479288221728596e-05,
              "gain_rel": -0.0024554334258004825,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.019513811211254773,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": 0.0003763962778589175,
              "gain_rel": 0.019288711660889055,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.625,
          "improved_groups": 5,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Mamba_SSMCarry_A",
          "baseline_mae": 0.012544646433787828,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.012362257709933995,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": 0.00026686203323987405,
              "gain_rel": 0.02158683628035278
            },
            "42": {
              "baseline_mae": 0.012727035157641663,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": 4.830852065375833e-05,
              "gain_rel": 0.003795740331930533
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.01976436239795006,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": 0.0003135447680164445,
              "gain_rel": 0.015864147889180835
            },
            "G2": {
              "baseline_mae": 0.005324930469625599,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": 1.625785877188736e-06,
              "gain_rel": 0.00030531588843507406
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.019423884586814537,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 0.0005021144205947028,
              "gain_rel": 0.02585036058830126
            },
            "G1/42": {
              "baseline_mae": 0.02010484020908558,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": 0.00012497511543818618,
              "gain_rel": 0.006216170540948078
            },
            "G2/3407": {
              "baseline_mae": 0.0053006308330534515,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": 3.1609645885043516e-05,
              "gain_rel": 0.005963374338000189
            },
            "G2/42": {
              "baseline_mae": 0.005349230106197746,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": -2.8358074130666912e-05,
              "gain_rel": -0.00530133749486876
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0001575852769468162,
          "gain_rel": 0.012561954438378991,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004029576930413684,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": 8.888526223424509e-05,
              "gain_rel": 0.022058212008157385,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.041560405885831306,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": 0.0011621473902618668,
              "gain_rel": 0.02796284986855876,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.0038481783862881398,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": -0.0001697021779246198,
              "gain_rel": -0.04409935322367174,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.0296192883892671,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": 0.00017284859749427256,
              "gain_rel": 0.005835676915077619,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003230424122756381,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": 1.323420616781805e-05,
              "gain_rel": 0.004096739519306795,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006844172791970233,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": -3.983283337466274e-05,
              "gain_rel": -0.00581996314023452,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.00435814889009414,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": 6.0544767976396935e-06,
              "gain_rel": 0.0013892312884034835,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006866976073681641,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": 2.7047293917957342e-05,
              "gain_rel": 0.003938748821569184,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004056933460723978,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": -2.7950304183863538e-05,
              "gain_rel": -0.006889515062166113,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.042939015285457995,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": 0.0008146796228245962,
              "gain_rel": 0.01897294610527552,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.003774551150356566,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": -0.00023817591796291854,
              "gain_rel": -0.06310046108142396,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02964886093980378,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": -4.865293892508324e-05,
              "gain_rel": -0.0016409716050766175,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.00400222040010339,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": 0.00020572082865235415,
              "gain_rel": 0.0514016740924712,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.040181796486204624,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": 0.0015096151576991443,
              "gain_rel": 0.0375696282822355,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.003921805622219714,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": -0.00010122843788632103,
              "gain_rel": -0.025811691765852095,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02958971583873042,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 0.0003943501339136353,
              "gain_rel": 0.01332727005770919,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0032356203260034385,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": 4.243417984950166e-05,
              "gain_rel": 0.01311469689706003,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.007221640287194309,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": -0.00015318306093548614,
              "gain_rel": -0.021211671426935547,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004430585772988946,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": -2.681424120501777e-06,
              "gain_rel": -0.000605207586059855,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006509074038604289,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": -1.991316183128089e-09,
              "gain_rel": -3.059292568064071e-07,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0032252279195093235,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": -1.596576751386556e-05,
              "gain_rel": -0.004950275736263173,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006466705296746157,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": 7.351739418616065e-05,
              "gain_rel": 0.01136860129116326,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.0042857120071993346,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 1.4790377715782899e-05,
              "gain_rel": 0.0034510899684666975,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.007224878108758992,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": 5.4096579152096945e-05,
              "gain_rel": 0.0074875421201243,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.75,
          "improved_groups": 6,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "QSR_BYPASS_A": {
        "CI_is_gate": false,
        "baseline": "QSR_BYPASS_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_BYPASS_A",
          "baseline_mae": 0.01820983863530122,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.017833436990212226,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": -9.895452395844787e-05,
              "gain_rel": -0.005548819558044726
            },
            "42": {
              "baseline_mae": 0.018586240280390215,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": 0.00042466292688857904,
              "gain_rel": 0.022848242596789636
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.022123886276440522,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": 8.260140721299755e-05,
              "gain_rel": 0.003733584876584674
            },
            "G2": {
              "baseline_mae": 0.014295790994161922,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": 0.0002431069957171371,
              "gain_rel": 0.017005494541464442
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.021565688398257184,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": -0.00018611118719901246,
              "gain_rel": -0.00862996737048528
            },
            "G1/42": {
              "baseline_mae": 0.02268208415462386,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": 0.00035131400162501103,
              "gain_rel": 0.015488612035388902
            },
            "G2/3407": {
              "baseline_mae": 0.014101185582167271,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": -1.1797860717879805e-05,
              "gain_rel": -0.0008366573611228611
            },
            "G2/42": {
              "baseline_mae": 0.014490396406156573,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": 0.000498011852152154,
              "gain_rel": 0.03436840775042996
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.00016285420146506385,
          "gain_rel": 0.008943198494321528,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008270625852471705,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": 8.377588800634675e-05,
              "gain_rel": 0.010129328723207815,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.028320778402955053,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": -0.001946880055997243,
              "gain_rel": -0.06874387519638589,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.009719156749241762,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": 0.000731607999640645,
              "gain_rel": 0.07527484312851743,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04218498410109357,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": 0.0014619017972022502,
              "gain_rel": 0.03465455370799471,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004818843745121014,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": 0.00045073485425586087,
              "gain_rel": 0.09353589327568905,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.023025871511170824,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": 0.0001948832064831811,
              "gain_rel": 0.00846366255403775,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010482950610789825,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": 4.388047879652808e-05,
              "gain_rel": 0.004185890063372335,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.018855498109566025,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": 0.0002829294433329792,
              "gain_rel": 0.015005142886649047,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008287246274549053,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": 6.706403204236044e-06,
              "gain_rel": 0.000809243864856782,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.02878921738454566,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": -0.003453561049782391,
              "gain_rel": -0.11996022690204482,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.010700765482597215,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": 0.0014347123175242702,
              "gain_rel": 0.13407567148888183,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04295110747680351,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.00341739833555392,
              "gain_rel": 0.07956484794715818,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008254005430394354,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": 0.00016084537280845572,
              "gain_rel": 0.01948694778127508,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.027852339421364444,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": -0.0004401990622120988,
              "gain_rel": -0.015804742845925514,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.00873754801588631,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 2.8503681757021532e-05,
              "gain_rel": 0.003262206022238403,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04141886072538363,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": -0.0004935947411494265,
              "gain_rel": -0.011917149156324476,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0050590715058357145,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": 0.0008820991416360292,
              "gain_rel": 0.1743598880977497,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.02309473381401855,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": 0.00019411459136285322,
              "gain_rel": 0.008405145213019312,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010998609203896807,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": 0.00011438497380475247,
              "gain_rel": 0.01039994891028821,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01880917110087522,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": 0.0008014487018049854,
              "gain_rel": 0.04260946415483948,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004578615984406314,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": 1.9370566875692545e-05,
              "gain_rel": 0.004230659863518611,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.0229570092083231,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": 0.000195651821603509,
              "gain_rel": 0.008522530954623441,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.009967292017682842,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": -2.662401621169458e-05,
              "gain_rel": -0.0026711383758458427,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01890182511825683,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": -0.00023558981513902705,
              "gain_rel": -0.012463865984638509,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.875,
          "improved_groups": 7,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_BYPASS_A",
          "baseline_mae": 0.01221244304525866,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.012116010016251774,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": 2.0614339557653225e-05,
              "gain_rel": 0.0017014132152418362
            },
            "42": {
              "baseline_mae": 0.012308876074265545,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": -0.0003698505627223597,
              "gain_rel": -0.03004746822462653
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.018983228471054596,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": -0.0004675891588790185,
              "gain_rel": -0.024631698427482602
            },
            "G2": {
              "baseline_mae": 0.005441657619462724,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": 0.00011835293571431371,
              "gain_rel": 0.021749427103059667
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018943562472271785,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 2.1792306051950788e-05,
              "gain_rel": 0.0011503805624654174
            },
            "G1/42": {
              "baseline_mae": 0.019022894469837407,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": -0.0009569706238099877,
              "gain_rel": -0.05030625730103034
            },
            "G2/3407": {
              "baseline_mae": 0.0052884575602317645,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": 1.9436373063356528e-05,
              "gain_rel": 0.0036752442166718903
            },
            "G2/42": {
              "baseline_mae": 0.005594857678693684,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": 0.0002172694983652709,
              "gain_rel": 0.038833784672070534
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.00017461811158235238,
          "gain_rel": -0.014298376740446364,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004144048983739039,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": 0.00020335731555960052,
              "gain_rel": 0.049072131231450336,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03858813429564145,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": -0.0018101241999279871,
              "gain_rel": -0.04690882917686024,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004104903638701708,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": 8.70230744889483e-05,
              "gain_rel": 0.0211997849763099,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02909582696613619,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": -0.0003506128256366356,
              "gain_rel": -0.012050278758005536,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0034379012475047174,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": 0.00022071133091615446,
              "gain_rel": 0.06419943885134868,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.007022133610026819,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": 0.00013812798468192285,
              "gain_rel": 0.019670372617902283,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004476506610130705,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": 0.00012441219683420515,
              "gain_rel": 0.027792251340062815,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006830089010188655,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": -9.839769575028905e-06,
              "gain_rel": -0.0014406502697623144,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004542782605372694,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": 0.0004578988404648531,
              "gain_rel": 0.10079699607973792,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03840749800763725,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": -0.003716837654996148,
              "gain_rel": -0.09677375116330314,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004211761449578742,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": 0.00019903438125925751,
              "gain_rel": 0.04725680303645042,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02892953581676094,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": -0.0007679780619679229,
              "gain_rel": -0.02654650481889096,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003745315362105384,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": -5.1184209345652484e-05,
              "gain_rel": -0.013666194805256639,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03876877058364565,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": 9.658925514016703e-05,
              "gain_rel": 0.002491419090315765,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.003998045827824674,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": -2.4988232281360906e-05,
              "gain_rel": -0.00625011151884593,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029262118115511437,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 6.675241069465168e-05,
              "gain_rel": 0.0022811886149576837,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.00359340932921818,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": 0.00040022318306424335,
              "gain_rel": 0.11137700896193757,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.007443231857551659,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": 6.84085094218639e-05,
              "gain_rel": 0.009190699783516602,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004691313846578861,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": 0.00025804664946941277,
              "gain_rel": 0.055005198523989864,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006651475681426034,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": 0.00014239965150556182,
              "gain_rel": 0.021408730682607298,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0032823931657912546,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": 4.119947876806557e-05,
              "gain_rel": 0.012551658709700613,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.00660103536250198,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": 0.00020784745994198352,
              "gain_rel": 0.031487099905976486,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.00426169937368255,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": -9.222255801001611e-06,
              "gain_rel": -0.002163985535430348,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0070087023389512745,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": -0.0001620791906556205,
              "gain_rel": -0.02312542077223852,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.625,
          "improved_groups": 5,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "QSR_PROJECTED_A": {
        "CI_is_gate": false,
        "baseline": "QSR_PROJECTED_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_PROJECTED_A",
          "baseline_mae": 0.018084605366528887,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.017809796149708512,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": -0.0001225953644621615,
              "gain_rel": -0.006883591672337472
            },
            "42": {
              "baseline_mae": 0.018359414583349266,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": 0.00019783722984762983,
              "gain_rel": 0.0107757918396295
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.02199833038494701,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": -4.295448428051282e-05,
              "gain_rel": -0.0019526247460082543
            },
            "G2": {
              "baseline_mae": 0.014170880348110763,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": 0.0001181963496659777,
              "gain_rel": 0.008340790886836853
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.021511948289000837,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": -0.00023985129645535952,
              "gain_rel": -0.01114967799443794
            },
            "G1/42": {
              "baseline_mae": 0.022484712480893187,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": 0.00015394232789433734,
              "gain_rel": 0.006846533084430267
            },
            "G2/3407": {
              "baseline_mae": 0.014107644010416184,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": -5.339432468966926e-06,
              "gain_rel": -0.0003784779701716764
            },
            "G2/42": {
              "baseline_mae": 0.014234116685805343,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": 0.00024173213180092405,
              "gain_rel": 0.016982587478855365
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 3.76209326927307e-05,
          "gain_rel": 0.0020802739086781393,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008147530469871026,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": -3.931949459433197e-05,
              "gain_rel": -0.004825940171654785,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.030318964424897968,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": 5.130596594567216e-05,
              "gain_rel": 0.001692207069695944,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.008970323727062794,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": -1.7225022538322823e-05,
              "gain_rel": -0.0019202230669062947,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04055650291795626,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": -0.00016657938593506172,
              "gain_rel": -0.004107340967539615,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0045214509424630345,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": 0.00015334205159788124,
              "gain_rel": 0.03391434598079462,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.023229826721644774,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": 0.0003988384169571306,
              "gain_rel": 0.0171692377104779,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010410726349975287,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": -2.8343782018009495e-05,
              "gain_rel": -0.00272255566664441,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.018521517378359963,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": -5.1051287873082885e-05,
              "gain_rel": -0.0027563231904924714,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008261249758071399,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": -1.9290113273418355e-05,
              "gain_rel": -0.0023350115101618304,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03268093708151864,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": 0.00043815864719058684,
              "gain_rel": 0.013407162900428869,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.009224065097763601,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": -4.198806730934361e-05,
              "gain_rel": -0.0045520133329852285,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.039772597986219106,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.00023888884496951757,
              "gain_rel": 0.006006367626582771,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008033811181670653,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": -5.934887591524558e-05,
              "gain_rel": -0.007387387452004296,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.027956991768277293,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": -0.00033554671529924945,
              "gain_rel": -0.012002246811117683,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.008716582356361989,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 7.538022232699698e-06,
              "gain_rel": 0.0008647910298464521,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.041340407849693415,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": -0.000572047616839641,
              "gain_rel": -0.01383749330484371,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004494551919140267,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": 0.00031757955494058146,
              "gain_rel": 0.07065877993046506,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.023705719649679234,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": 0.0008051004270235376,
              "gain_rel": 0.03396228585004934,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.010838823156840866,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": -4.540107325118857e-05,
              "gain_rel": -0.004188745640944785,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.017897372017561006,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": -0.0001103503815092291,
              "gain_rel": -0.006165731002347867,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.004548349965785801,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": -1.0895451744819852e-05,
              "gain_rel": -0.0023954734852812687,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.02275393379361031,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": -7.423593109279897e-06,
              "gain_rel": -0.00032625537090050634,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.009982629543109708,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": -1.1286490784828684e-05,
              "gain_rel": -0.0011306130049290408,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01914566273915892,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": 8.247805763063332e-06,
              "gain_rel": 0.0004307923875726677,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.375,
          "improved_groups": 3,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_PROJECTED_A",
          "baseline_mae": 0.012477370244619715,
          "baseline_model_seed_count": 2,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.01207668039579746,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": -1.8715280896660844e-05,
              "gain_rel": -0.0015497040811954862
            },
            "42": {
              "baseline_mae": 0.01287806009344197,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": 0.00019933345645406497,
              "gain_rel": 0.015478531316651773
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.019468353866690057,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": 1.7536236756442863e-05,
              "gain_rel": 0.0009007560103192389
            },
            "G2": {
              "baseline_mae": 0.005486386622549374,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": 0.00016308193880096387,
              "gain_rel": 0.02972483530976243
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018909612727552823,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": -1.2157438667011189e-05,
              "gain_rel": -0.0006429237257353676
            },
            "G1/42": {
              "baseline_mae": 0.020027095005827292,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": 4.7229912179896916e-05,
              "gain_rel": 0.002358300700433808
            },
            "G2/3407": {
              "baseline_mae": 0.005243748064042099,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": -2.5273123126308764e-05,
              "gain_rel": -0.004819667691438857
            },
            "G2/42": {
              "baseline_mae": 0.005729025181056649,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": 0.0003514370007282365,
              "gain_rel": 0.06134324594876684
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 9.030908777870293e-05,
          "gain_rel": 0.007237830248536908,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004002686252668336,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": 6.19945844888975e-05,
              "gain_rel": 0.015488244787502306,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.040433770641029654,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": 3.551214546021475e-05,
              "gain_rel": 0.0008782793416792856,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004002899791471441,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": -1.4980772741318357e-05,
              "gain_rel": -0.003742480082373363,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029434058781590805,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": -1.2381010182020702e-05,
              "gain_rel": -0.000420635505075646,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003266411092991614,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": 4.922117640305092e-05,
              "gain_rel": 0.015068886004171212,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.007516396148281592,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": 0.0006323905229366957,
              "gain_rel": 0.084134804826815,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004353193076641814,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": 1.0986633453141659e-06,
              "gain_rel": 0.00025238102835578987,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.006809546172282477,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": -3.0382607481206636e-05,
              "gain_rel": -0.004461766865591684,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.004124077344055401,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": 3.919357914755964e-05,
              "gain_rel": 0.009503599442443708,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.04233459520036522,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": 0.0002102595377318217,
              "gain_rel": 0.004966612689614375,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.0039980585516878765,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": -1.4668516631607953e-05,
              "gain_rel": -0.003668909907638868,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029651648927200666,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": -4.586495152819614e-05,
              "gain_rel": -0.0015467926131461226,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0038812951612812716,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": 8.479558983023536e-05,
              "gain_rel": 0.02184724075513059,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.03853294608169408,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": -0.00013923524681139915,
              "gain_rel": -0.003613407771007312,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004007741031255005,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": -1.529302885102963e-05,
              "gain_rel": -0.0038158725156552066,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02921646863598094,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 2.1102931164154737e-05,
              "gain_rel": 0.0007222957513135539,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003307935024493997,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": 0.00011474887834005999,
              "gain_rel": 0.03468897589897877,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.008724546396085147,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": 0.001349723047955352,
              "gain_rel": 0.1547040942507906,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.0044321768503112246,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": -1.090346798223417e-06,
              "gain_rel": -0.00024600706042378557,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0064514424533362305,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": -5.76335765842418e-05,
              "gain_rel": -0.008933440389666312,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.003224887161489231,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": -1.630652553395815e-05,
              "gain_rel": -0.005056463906299254,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.006308245900478037,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": -8.494200208195891e-05,
              "gain_rel": -0.013465233191927732,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.004274209302972405,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 3.2876734888534834e-06,
              "gain_rel": 0.0007691886980282279,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0071676498912287235,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": -3.1316383781714724e-06,
              "gain_rel": -0.00043691285507733237,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.625,
          "improved_groups": 5,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "Ridge_RAW_A": {
        "CI_is_gate": false,
        "baseline": "Ridge_RAW_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_RAW_A",
          "baseline_mae": 0.02131112346336149,
          "baseline_model_seed_count": 1,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.02131112346336149,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": 0.0033787319491908156,
              "gain_rel": 0.1585431174006194
            },
            "42": {
              "baseline_mae": 0.02131112346336149,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": 0.0031495461098598534,
              "gain_rel": 0.1477888350313683
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.026712329144166137,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": 0.004671044274938613,
              "gain_rel": 0.17486473192693305
            },
            "G2": {
              "baseline_mae": 0.015909917782556845,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": 0.0018572337841120598,
              "gain_rel": 0.11673434203087303
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.026712329144166137,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": 0.004960529558709941,
              "gain_rel": 0.1857018731664326
            },
            "G1/42": {
              "baseline_mae": 0.026712329144166137,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": 0.004381558991167288,
              "gain_rel": 0.16402759068743364
            },
            "G2/3407": {
              "baseline_mae": 0.015909917782556845,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": 0.0017969343396716936,
              "gain_rel": 0.11294428822515967
            },
            "G2/42": {
              "baseline_mae": 0.015909917782556845,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": 0.001917533228552426,
              "gain_rel": 0.12052439583658639
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.003264139029525333,
          "gain_rel": 0.1531659762159938,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011824774274180725,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": 0.003637924309715367,
              "gain_rel": 0.3076527488274121,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.039261540599767275,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": 0.00899388214081498,
              "gain_rel": 0.2290761392299591,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.01295625784790394,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": 0.003968709098302823,
              "gain_rel": 0.306316001494589,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04280674385481261,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": 0.0020836615509212883,
              "gain_rel": 0.048676011377749996,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007784022358797737,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": 0.0034159134679325838,
              "gain_rel": 0.4388365436889856,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.01739911662834624,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": -0.005431871676341404,
              "gain_rel": -0.3121923826576301,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.013533092143742285,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": 0.003094022011748989,
              "gain_rel": 0.22862639069369434,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.024923439999341112,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": 0.006350871333108066,
              "gain_rel": 0.2548151993976739,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011824774274180725,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": 0.0035442344028359073,
              "gain_rel": 0.29972956106018084,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.039261540599767275,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": 0.007018762165439223,
              "gain_rel": 0.1787694027849948,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.01295625784790394,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": 0.0036902046828309956,
              "gain_rel": 0.28482025644681,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04280674385481261,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.0032730347135630222,
              "gain_rel": 0.07646072601700693,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011824774274180725,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": 0.0037316142165948266,
              "gain_rel": 0.3155759365946434,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.039261540599767275,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": 0.010969002116190733,
              "gain_rel": 0.27938287567492326,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.01295625784790394,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 0.004247213513774651,
              "gain_rel": 0.3278117465423679,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04280674385481261,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": 0.0008942883882795544,
              "gain_rel": 0.020891296738493055,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007784022358797737,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": 0.0036070499945980517,
              "gain_rel": 0.4633915254009073,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.01739911662834624,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": -0.005501502594309458,
              "gain_rel": -0.31619436272681434,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.013533092143742285,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": 0.002648867913650231,
              "gain_rel": 0.1957326445069001,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.024923439999341112,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": 0.0069157176002708765,
              "gain_rel": 0.27747845403578736,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007784022358797737,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": 0.003224776941267116,
              "gain_rel": 0.4142815619770639,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.01739911662834624,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": -0.005362240758373351,
              "gain_rel": -0.30819040258844593,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.013533092143742285,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": 0.0035391761098477487,
              "gain_rel": 0.2615201368804887,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.024923439999341112,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": 0.005786025065945256,
              "gain_rel": 0.2321519447595604,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.875,
          "improved_groups": 7,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_RAW_A",
          "baseline_mae": 0.013630875915947319,
          "baseline_model_seed_count": 1,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.013630875915947319,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": 0.0015354802392531976,
              "gain_rel": 0.1126472171503503
            },
            "42": {
              "baseline_mae": 0.013630875915947319,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": 0.000952149278959414,
              "gain_rel": 0.06985239135259501
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.02034234509287953,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": 0.0008915274629459173,
              "gain_rel": 0.043826189108254796
            },
            "G2": {
              "baseline_mae": 0.006919406739015106,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": 0.001596102055266696,
              "gain_rel": 0.23067036170414254
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.02034234509287953,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 0.0014205749266596977,
              "gain_rel": 0.06983339040674048
            },
            "G1/42": {
              "baseline_mae": 0.02034234509287953,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": 0.0003624799992321369,
              "gain_rel": 0.01781898780976911
            },
            "G2/3407": {
              "baseline_mae": 0.006919406739015106,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": 0.0016503855518466984,
              "gain_rel": 0.2385154701978989
            },
            "G2/42": {
              "baseline_mae": 0.006919406739015106,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": 0.0015418185586866936,
              "gain_rel": 0.22282525321038618
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0012438147591063067,
          "gain_rel": 0.09124980425147271,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011287618783454577,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": 0.007346927115275138,
              "gain_rel": 0.6508837033054558,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.0333394143083324,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": -0.00705884418723704,
              "gain_rel": -0.2117267004739447,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.006925223915231928,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": 0.0029073433510191683,
              "gain_rel": 0.41981940029758597,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02981712336449922,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": 0.0003706835727263942,
              "gain_rel": 0.012431902574737858,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0050389458472098435,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": 0.0018217559306212805,
              "gain_rel": 0.361535127754949,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004123231373412687,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": -0.002760774251932209,
              "gain_rel": -0.6695656881479322,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.007902463774930757,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": 0.0035503693616342567,
              "gain_rel": 0.4492737281374461,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01061298596050714,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": 0.0037730571807434556,
              "gain_rel": 0.3555132546847505,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011287618783454577,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": 0.007202735018546735,
              "gain_rel": 0.6381093441164513,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.0333394143083324,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": -0.008784921354301,
              "gain_rel": -0.2634995705999975,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.006925223915231928,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": 0.0029124968469124435,
              "gain_rel": 0.42056356336817496,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02981712336449922,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": 0.00011960948577035765,
              "gain_rel": 0.0040114361237397825,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011287618783454577,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": 0.007491119212003541,
              "gain_rel": 0.6636580624944602,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.0333394143083324,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": -0.005332767020173081,
              "gain_rel": -0.1599538303478919,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.006925223915231928,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": 0.002902189855125893,
              "gain_rel": 0.419075237226997,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02981712336449922,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 0.0006217576596824342,
              "gain_rel": 0.02085236902573605,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0050389458472098435,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": 0.0018457597010559067,
              "gain_rel": 0.3662987769709686,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004123231373412687,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": -0.003251591974717108,
              "gain_rel": -0.7886028408892934,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.007902463774930757,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": 0.003469196577821309,
              "gain_rel": 0.4390018956906521,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01061298596050714,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": 0.004103909930586667,
              "gain_rel": 0.3866875868731068,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.0050389458472098435,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": 0.0017977521601866544,
              "gain_rel": 0.3567714785389295,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004123231373412687,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": -0.0022699565291473094,
              "gain_rel": -0.5505285354065707,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.007902463774930757,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 0.0036315421454472053,
              "gain_rel": 0.4595455605842401,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.01061298596050714,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": 0.0034422044309002442,
              "gain_rel": 0.3243389224963941,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.75,
          "improved_groups": 6,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      },
      "Ridge_S_A": {
        "CI_is_gate": false,
        "baseline": "Ridge_S_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_S_A",
          "baseline_mae": 0.03567932298405481,
          "baseline_model_seed_count": 1,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.03567932298405481,
              "candidate_mae": 0.017932391514170674,
              "gain_abs": 0.017746931469884136,
              "gain_rel": 0.49740101508695356
            },
            "42": {
              "baseline_mae": 0.03567932298405481,
              "candidate_mae": 0.018161577353501636,
              "gain_abs": 0.017517745630553173,
              "gain_rel": 0.49097752326696065
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.0433660103533787,
              "candidate_mae": 0.022041284869227525,
              "gain_abs": 0.021324725484151173,
              "gain_rel": 0.4917382371673427
            },
            "G2": {
              "baseline_mae": 0.027992635614730914,
              "candidate_mae": 0.014052683998444785,
              "gain_abs": 0.013939951616286129,
              "gain_rel": 0.49798639214059337
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.0433660103533787,
              "candidate_mae": 0.021751799585456196,
              "gain_abs": 0.0216142107679225,
              "gain_rel": 0.4984136329764657
            },
            "G1/42": {
              "baseline_mae": 0.0433660103533787,
              "candidate_mae": 0.02233077015299885,
              "gain_abs": 0.02103524020037985,
              "gain_rel": 0.4850628413582198
            },
            "G2/3407": {
              "baseline_mae": 0.027992635614730914,
              "candidate_mae": 0.014112983442885151,
              "gain_abs": 0.013879652171845763,
              "gain_rel": 0.4958322739907242
            },
            "G2/42": {
              "baseline_mae": 0.027992635614730914,
              "candidate_mae": 0.013992384554004419,
              "gain_abs": 0.014000251060726495,
              "gain_rel": 0.5001405102904626
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.018046984433836157,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.017632338550218653,
          "gain_rel": 0.49418926917695705,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.041155702053186985,
              "batteries": 4,
              "candidate_mae": 0.008186849964465358,
              "gain_abs": 0.03296885208872163,
              "gain_rel": 0.8010761679175051,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05472506744419133,
              "batteries": 3,
              "candidate_mae": 0.030267658458952296,
              "gain_abs": 0.024457408985239036,
              "gain_rel": 0.44691418626721147,
              "points": 7695,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.025954131670500813,
              "batteries": 4,
              "candidate_mae": 0.008987548749601117,
              "gain_abs": 0.016966582920899698,
              "gain_rel": 0.6537141421758191,
              "points": 3597,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.05162914024563566,
              "batteries": 3,
              "candidate_mae": 0.04072308230389132,
              "gain_abs": 0.010906057941744339,
              "gain_rel": 0.21123841864994555,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.03349219063393603,
              "batteries": 2,
              "candidate_mae": 0.004368108890865153,
              "gain_abs": 0.029124081743070872,
              "gain_rel": 0.8695782865143745,
              "points": 998,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.017726663033499263,
              "batteries": 4,
              "candidate_mae": 0.022830988304687643,
              "gain_abs": -0.005104325271188381,
              "gain_rel": -0.28794620067761173,
              "points": 1437,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.03274115648660461,
              "batteries": 3,
              "candidate_mae": 0.010439070131993296,
              "gain_abs": 0.022302086354611315,
              "gain_rel": 0.6811636712874136,
              "points": 1668,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.02801053230488376,
              "batteries": 3,
              "candidate_mae": 0.018572568666233046,
              "gain_abs": 0.009437963638650713,
              "gain_rel": 0.3369433874344888,
              "points": 2402,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.041155702053186985,
              "batteries": 4,
              "candidate_mae": 0.008280539871344817,
              "gain_abs": 0.032875162181842166,
              "gain_rel": 0.7987996934022998,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05472506744419133,
              "batteries": 3,
              "candidate_mae": 0.03224277843432805,
              "gain_abs": 0.02248228900986328,
              "gain_rel": 0.41082249981310187,
              "points": 7695,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.025954131670500813,
              "batteries": 4,
              "candidate_mae": 0.009266053165072945,
              "gain_abs": 0.016688078505427868,
              "gain_rel": 0.6429835032545265,
              "points": 3597,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.05162914024563566,
              "batteries": 3,
              "candidate_mae": 0.03953370914124959,
              "gain_abs": 0.012095431104386073,
              "gain_rel": 0.23427527645898635,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.041155702053186985,
              "batteries": 4,
              "candidate_mae": 0.008093160057585898,
              "gain_abs": 0.03306254199560109,
              "gain_rel": 0.8033526424327104,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05472506744419133,
              "batteries": 3,
              "candidate_mae": 0.028292538483576542,
              "gain_abs": 0.02643252896061479,
              "gain_rel": 0.48300587272132106,
              "points": 7695,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.025954131670500813,
              "batteries": 4,
              "candidate_mae": 0.00870904433412929,
              "gain_abs": 0.017245087336371524,
              "gain_rel": 0.6644447810971116,
              "points": 3597,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.05162914024563566,
              "batteries": 3,
              "candidate_mae": 0.041912455466533056,
              "gain_abs": 0.009716684779102605,
              "gain_rel": 0.18820156084090478,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.03349219063393603,
              "batteries": 2,
              "candidate_mae": 0.004176972364199685,
              "gain_abs": 0.02931521826973634,
              "gain_rel": 0.8752851848404517,
              "points": 998,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.017726663033499263,
              "batteries": 4,
              "candidate_mae": 0.022900619222655696,
              "gain_abs": -0.005173956189156434,
              "gain_rel": -0.29187423371104093,
              "points": 1437,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.03274115648660461,
              "batteries": 3,
              "candidate_mae": 0.010884224230092054,
              "gain_abs": 0.021856932256512557,
              "gain_rel": 0.6675675083577113,
              "points": 1668,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.02801053230488376,
              "batteries": 3,
              "candidate_mae": 0.018007722399070236,
              "gain_abs": 0.010002809905813523,
              "gain_rel": 0.35710888307786604,
              "points": 2402,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.03349219063393603,
              "batteries": 2,
              "candidate_mae": 0.004559245417530621,
              "gain_abs": 0.028932945216405406,
              "gain_rel": 0.8638713881882973,
              "points": 998,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.017726663033499263,
              "batteries": 4,
              "candidate_mae": 0.02276135738671959,
              "gain_abs": -0.005034694353220327,
              "gain_rel": -0.2840181676441826,
              "points": 1437,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.03274115648660461,
              "batteries": 3,
              "candidate_mae": 0.009993916033894537,
              "gain_abs": 0.022747240452710073,
              "gain_rel": 0.6947598342171161,
              "points": 1668,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.02801053230488376,
              "batteries": 3,
              "candidate_mae": 0.019137414933395856,
              "gain_abs": 0.008873117371487903,
              "gain_rel": 0.3167778917911116,
              "points": 2402,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.875,
          "improved_groups": 7,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 23766,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_S_A",
          "baseline_mae": 0.016253792908323777,
          "baseline_model_seed_count": 1,
          "batteries": 26,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.016253792908323777,
              "candidate_mae": 0.012095395676694121,
              "gain_abs": 0.004158397231629656,
              "gain_rel": 0.25584165216600535
            },
            "42": {
              "baseline_mae": 0.016253792908323777,
              "candidate_mae": 0.012678726636987905,
              "gain_abs": 0.003575066271335872,
              "gain_rel": 0.2199527391237423
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.024582410470089,
              "candidate_mae": 0.019450817629933614,
              "gain_abs": 0.005131592840155387,
              "gain_rel": 0.2087505961386222
            },
            "G2": {
              "baseline_mae": 0.00792517534655855,
              "candidate_mae": 0.00532330468374841,
              "gain_abs": 0.00260187066281014,
              "gain_rel": 0.3283044915769572
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.024582410470089,
              "candidate_mae": 0.018921770166219834,
              "gain_abs": 0.0056606403038691674,
              "gain_rel": 0.23027197885076536
            },
            "G1/42": {
              "baseline_mae": 0.024582410470089,
              "candidate_mae": 0.019979865093647395,
              "gain_abs": 0.004602545376441607,
              "gain_rel": 0.18722921342647905
            },
            "G2/3407": {
              "baseline_mae": 0.00792517534655855,
              "candidate_mae": 0.005269021187168408,
              "gain_abs": 0.0026561541593901426,
              "gain_rel": 0.33515399259191886
            },
            "G2/42": {
              "baseline_mae": 0.00792517534655855,
              "candidate_mae": 0.005377588180328413,
              "gain_abs": 0.0025475871662301378,
              "gain_rel": 0.32145499056199545
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.012387061156841012,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.003866731751482765,
          "gain_rel": 0.23789719564487385,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011321794637803645,
              "batteries": 4,
              "candidate_mae": 0.0039406916681794385,
              "gain_abs": 0.007381102969624206,
              "gain_rel": 0.651937542214252,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05033657715388764,
              "batteries": 3,
              "candidate_mae": 0.04039825849556944,
              "gain_abs": 0.0099383186583182,
              "gain_rel": 0.19743731537277628,
              "points": 280,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004816176045180922,
              "batteries": 4,
              "candidate_mae": 0.0040178805642127596,
              "gain_abs": 0.0007982954809681621,
              "gain_rel": 0.16575296946774581,
              "points": 360,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03185509404348381,
              "batteries": 3,
              "candidate_mae": 0.029446439791772826,
              "gain_abs": 0.0024086542517109816,
              "gain_rel": 0.07561284384918303,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007747988517130983,
              "batteries": 2,
              "candidate_mae": 0.003217189916588563,
              "gain_abs": 0.00453079860054242,
              "gain_rel": 0.5847709493276506,
              "points": 183,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004930754489720643,
              "batteries": 4,
              "candidate_mae": 0.006884005625344896,
              "gain_abs": -0.0019532511356242527,
              "gain_rel": -0.3961363600025675,
              "points": 342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.01212782951465339,
              "batteries": 3,
              "candidate_mae": 0.0043520944132965,
              "gain_abs": 0.0077757351013568905,
              "gain_rel": 0.6411481206890233,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0068941288647291835,
              "batteries": 3,
              "candidate_mae": 0.006839928779763684,
              "gain_abs": 5.420008496549982e-05,
              "gain_rel": 0.00786177427619478,
              "points": 274,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011321794637803645,
              "batteries": 4,
              "candidate_mae": 0.004084883764907841,
              "gain_abs": 0.007236910872895803,
              "gain_rel": 0.6392017435762037,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05033657715388764,
              "batteries": 3,
              "candidate_mae": 0.0421243356626334,
              "gain_abs": 0.00821224149125424,
              "gain_rel": 0.16314660144943896,
              "points": 280,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004816176045180922,
              "batteries": 4,
              "candidate_mae": 0.004012727068319484,
              "gain_abs": 0.0008034489768614372,
              "gain_rel": 0.1668230084042236,
              "points": 360,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03185509404348381,
              "batteries": 3,
              "candidate_mae": 0.029697513878728862,
              "gain_abs": 0.002157580164754945,
              "gain_rel": 0.06773108758711369,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011321794637803645,
              "batteries": 4,
              "candidate_mae": 0.0037964995714510363,
              "gain_abs": 0.007525295066352609,
              "gain_rel": 0.6646733408523003,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "584101e66b5d251a",
              "baseline_mae": 0.05033657715388764,
              "batteries": 3,
              "candidate_mae": 0.03867218132850548,
              "gain_abs": 0.01166439582538216,
              "gain_rel": 0.23172802929611364,
              "points": 280,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "edffbc3afa3a0caa",
              "baseline_mae": 0.004816176045180922,
              "batteries": 4,
              "candidate_mae": 0.004023034060106035,
              "gain_abs": 0.0007931419850748869,
              "gain_rel": 0.16468293053126803,
              "points": 360,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03185509404348381,
              "batteries": 3,
              "candidate_mae": 0.029195365704816786,
              "gain_abs": 0.0026597283386670216,
              "gain_rel": 0.0834946001112525,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007747988517130983,
              "batteries": 2,
              "candidate_mae": 0.003193186146153937,
              "gain_abs": 0.004554802370977046,
              "gain_rel": 0.5878690141197643,
              "points": 183,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004930754489720643,
              "batteries": 4,
              "candidate_mae": 0.007374823348129795,
              "gain_abs": -0.0024440688584091517,
              "gain_rel": -0.4956784734475033,
              "points": 342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.01212782951465339,
              "batteries": 3,
              "candidate_mae": 0.004433267197109448,
              "gain_abs": 0.007694562317543943,
              "gain_rel": 0.6344550200220926,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0068941288647291835,
              "batteries": 3,
              "candidate_mae": 0.006509076029920472,
              "gain_abs": 0.0003850528348087112,
              "gain_rel": 0.05585228277044063,
              "points": 274,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "877bc92395d58085",
              "baseline_mae": 0.007747988517130983,
              "batteries": 2,
              "candidate_mae": 0.003241193687023189,
              "gain_abs": 0.004506794830107794,
              "gain_rel": 0.5816728845355367,
              "points": 183,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4ced1ba10056afee",
              "baseline_mae": 0.004930754489720643,
              "batteries": 4,
              "candidate_mae": 0.006393187902559996,
              "gain_abs": -0.001462433412839353,
              "gain_rel": -0.2965942465576315,
              "points": 342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "327bf641296e66e4",
              "baseline_mae": 0.01212782951465339,
              "batteries": 3,
              "candidate_mae": 0.004270921629483552,
              "gain_abs": 0.00785690788516984,
              "gain_rel": 0.647841221355954,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "4bfc87f59553beb6",
              "baseline_mae": 0.0068941288647291835,
              "batteries": 3,
              "candidate_mae": 0.007170781529606895,
              "gain_abs": -0.00027665266487771154,
              "gain_rel": -0.04012873421805107,
              "points": 274,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.875,
          "improved_groups": 7,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 2339,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 8,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "COMPLETE",
        "test_results_used": false
      }
    },
    "B": {
      "HierGRU_Flow_B": {
        "CI_is_gate": false,
        "baseline": "HierGRU_Flow_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "HierGRU_Flow_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:0c662532c7e32c3f",
            "MISSING_MODEL_SPLIT_SEED:a7153b9b14b4ae24",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:60c4f45b1491b67c",
            "MISSING_MODEL_SPLIT_SEED:6b1f4fe9d2b3c21b",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:df420d7ca7cc76c6",
          "full:75f4449486a9ccfa",
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:a694de51bc8f2414",
          "full:9d42c26518625875",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "near:a1c73e867f616b6a",
          "near:fddf30e5b2e19816",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:61b37421feabea44",
          "near:4dce804bc70652d1",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a"
        ],
        "near": {
          "baseline": "HierGRU_Flow_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:0c662532c7e32c3f",
            "MISSING_MODEL_SPLIT_SEED:a7153b9b14b4ae24",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:60c4f45b1491b67c",
            "MISSING_MODEL_SPLIT_SEED:6b1f4fe9d2b3c21b",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      },
      "HierMamba_Flow_B": {
        "CI_is_gate": false,
        "baseline": "HierMamba_Flow_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "HierMamba_Flow_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:e48c949191e3ff74",
            "MISSING_MODEL_SPLIT_SEED:5c0a6474f129d426",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:625a90b7ad68182b",
            "MISSING_MODEL_SPLIT_SEED:c15861268e893b80",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:04380c4ba326a6f1",
          "full:857d39141b4d84ef",
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:f48026bf5b415e5b",
          "full:4debb7f259eb211c",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "near:6c7ff872baa9867c",
          "near:26a7814ae09f5177",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:2e750de14cca2cfc",
          "near:d05067d46d45293b",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a"
        ],
        "near": {
          "baseline": "HierMamba_Flow_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:e48c949191e3ff74",
            "MISSING_MODEL_SPLIT_SEED:5c0a6474f129d426",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:625a90b7ad68182b",
            "MISSING_MODEL_SPLIT_SEED:c15861268e893b80",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      },
      "QSR_BYPASS_B": {
        "CI_is_gate": false,
        "baseline": "QSR_BYPASS_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "QSR_BYPASS_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:1677400c237f1308",
            "MISSING_MODEL_SPLIT_SEED:3c4619a2c759b565",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:e715733c1f2beb62",
            "MISSING_MODEL_SPLIT_SEED:5f15ad948b78dbac",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:ff93ca5333965d8b",
          "full:6e16d709b6b0268e",
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:4105f22222c6baa4",
          "full:8a025edd2cd55d98",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "near:83310ebdbdcb7576",
          "near:03c81a482f328ea3",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:5b3dcab138575c46",
          "near:75d4b4488a302b5a",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a"
        ],
        "near": {
          "baseline": "QSR_BYPASS_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:1677400c237f1308",
            "MISSING_MODEL_SPLIT_SEED:3c4619a2c759b565",
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:e715733c1f2beb62",
            "MISSING_MODEL_SPLIT_SEED:5f15ad948b78dbac",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      },
      "QSR_PROJECTED_B": {
        "CI_is_gate": false,
        "baseline": "QSR_PROJECTED_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "QSR_PROJECTED_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:9558c53760d6684b",
            "MISSING_MODEL_SPLIT_SEED:d6faffd3b8e1ce8c",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:eda9cf57683e8a02",
            "MISSING_MODEL_SPLIT_SEED:c803acc3bdcc4b72"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:e125f11d92c37bef",
          "full:aad2678a84a80cfc",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "full:547892c6626319c8",
          "full:7b37803b2f209fa2",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:00aad19dfa5e13c5",
          "near:09fb4d41fc9d1331",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a",
          "near:e1471414f050ac36",
          "near:462f8efb5ecdab3a"
        ],
        "near": {
          "baseline": "QSR_PROJECTED_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:9558c53760d6684b",
            "MISSING_MODEL_SPLIT_SEED:d6faffd3b8e1ce8c",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:eda9cf57683e8a02",
            "MISSING_MODEL_SPLIT_SEED:c803acc3bdcc4b72"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      },
      "Ridge_RAW_B": {
        "CI_is_gate": false,
        "baseline": "Ridge_RAW_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "Ridge_RAW_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:f19ec4598af8f404",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:34080c2f6afbcdec"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:206bcaa4e8018b29",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "full:d57fa4309ecd2aca",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:38bec6c4ea55c9e6",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a",
          "near:c0fa6387ca620b86"
        ],
        "near": {
          "baseline": "Ridge_RAW_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:f19ec4598af8f404",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:34080c2f6afbcdec"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      },
      "Ridge_S_B": {
        "CI_is_gate": false,
        "baseline": "Ridge_S_B",
        "candidate": "QSR_FULL_B",
        "full": {
          "baseline": "Ridge_S_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:8c10607190e4cb4b",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:45cb90bb75d4beaa"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [
          "full:353d79b5ce4eed6b",
          "full:347286d2330c0008",
          "full:fcf5b22c429e7df0",
          "full:fb386999fc40f42f",
          "full:dd182d6414d13de8",
          "full:6c2105b0ac313cd6",
          "near:2cdbc2cb062a8717",
          "near:47687b8555630055",
          "near:5f13a66837721abf",
          "near:4be4f1dcd882d6af",
          "near:e9402504fbda295a",
          "near:a72a6cc8bce6d4e3"
        ],
        "near": {
          "baseline": "Ridge_S_B",
          "by_seed": {},
          "by_split": {},
          "by_split_seed": {},
          "candidate": "QSR_FULL_B",
          "group_pairs": [],
          "group_seed_pairs": [],
          "improved_group_fraction": null,
          "issues": [
            "MISSING_MODEL_SPLIT_SEED:ed50f938777315eb",
            "MISSING_MODEL_SPLIT_SEED:15ef6d934aa34ed6",
            "MISSING_MODEL_SPLIT_SEED:8c10607190e4cb4b",
            "MISSING_MODEL_SPLIT_SEED:fd02d51eb88d28ad",
            "MISSING_MODEL_SPLIT_SEED:4397bd070c3985c8",
            "MISSING_MODEL_SPLIT_SEED:45cb90bb75d4beaa"
          ],
          "population": "all",
          "status": "EXECUTION_LIMITED",
          "tested_groups": 0,
          "window": "near"
        },
        "no_stage_route": false,
        "population": "all",
        "scope": "source_validation",
        "source_validation_only": true,
        "status": "EXECUTION_LIMITED",
        "test_results_used": false
      }
    }
  },
  "conditional_B_training_authorization_checked_by_driver": true,
  "gates": {
    "A": {
      "HierGRU_Flow_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "HierMamba_Flow_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "Mamba_SSMCarry_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": true,
        "full_positive_each_G": true,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "QSR_BYPASS_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": true,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "QSR_PROJECTED_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "Ridge_RAW_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": true,
        "full_positive_at_least_3_of_4_split_seed": true,
        "full_positive_each_G": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "Ridge_S_A": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": true,
        "full_positive_at_least_3_of_4_split_seed": true,
        "full_positive_each_G": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      }
    },
    "B": {
      "HierGRU_Flow_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "HierMamba_Flow_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "QSR_BYPASS_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "QSR_PROJECTED_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "Ridge_RAW_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "Ridge_S_B": {
        "complete_matched_support": false,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      }
    }
  },
  "lock_sha256": "6253ab03e55e403a93cbf05144ee7ddfd4e61c8ea3fb9b8e4705a1f186c74dba",
  "missing_reference_fails_closed": true,
  "new_neural_units_authorized": 0,
  "paired_source_validation_support": {
    "P1": {
      "G1": "5a7ae9329f26fd78428285a8e4ee72da5ad7efbee41cc6cf7ba6eb5d0c8bd336",
      "G2": "73efa521380a7fe3ba89fd55a87bb1b00a668f3564275c4ac7556aecf043c442"
    }
  },
  "population": "all",
  "reference_inventory_sha256": "692f7d0c07bb38714fcd452801c309e0873b16348363e8203507dea44eb812f2",
  "selected_engineering_sha256": {
    "P1": "60d008c6ff774285f6ce3c71c8f427db2f5820f76fcafa19c0fdf249bcc3ce6e"
  },
  "selected_units": [],
  "selected_units_sha256": "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945",
  "source_evidence_sha256": {
    "P1": "343354a1bfea61ae0d7accf7a68bd11130c411d46ca0d0a5ed521381628d4e7b"
  },
  "source_selection_sha256": {
    "P1": "eeb41117f84c01f92ba7e7bf8ac60e3a2175623e6f5c1ac1edc869edf37b9961"
  },
  "source_validation_inputs": {
    "P1": [
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G1__QSR_FULL_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "807ce717deef2ac143e46cc18f23fe0109c648174ccd7b63e956c2400e305de6",
        "sha256": "643f6647b851b11d57f2b699d6dfc5b171e993b737d6ce9531fa4fd67ccfd16b",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G1__QSR_FULL_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "f18af106a3715a9a746f7b251b0b964194ee4e9346bcc6aa4fb9a7854d28a720",
        "sha256": "5576a9407fb10f09861e4cfa9b48db157b5bc50aa77cbe79ca888092f3e55db6",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G1__QSR_PROJECTED_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "41401640b6869a9af09a3919a0c03960ee2e2034a4b14d60b829b414f3a347fc",
        "sha256": "e72e6e2835126fc42cf55dfd74e9e41580952f932b91ac129266d9bc537eb0c9",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G1__QSR_PROJECTED_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "91887d532c2c38a4b02c25dcea5a18bce8ce06b36928e0d48fbde2c901477e31",
        "sha256": "2d0e4fa40e4899dcb5b17adc4b88813354c3a1ec1238ea2e1f03e1133792b9c1",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G1__QSR_BYPASS_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "8b733930fed4e0f501f91adb284b4e5603b9dee665889c4ec093d7214f94cae6",
        "sha256": "1ded50e09d6ec26d88ba04f4a25d665e5a2f17b144ce340075e158e116451b74",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G1__QSR_BYPASS_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "c0b078933f95fdf6eaf5d41942c2f859c9e4b27d07735a38e9da29bfd45ffebd",
        "sha256": "a0c127a5cbd9e9cd9fc710095c9248b2bbda4b87093611df7a4a597f0ca5aa32",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G2__QSR_FULL_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "05243e4d392897c9447ca5028c5d2fd733e809ed9a6d1560c79f51fa630976ef",
        "sha256": "260d9d100e06b13199ac6dfbb938de9ba8eea4c810095b05c4f64e4c0256e654",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_FULL_A",
        "path": "runs/G2__QSR_FULL_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "28f8d8c3b30271eafce4268da50594365fe75515d94172cbfb73c64cad30b35f",
        "sha256": "9ce1e9cb51d95c9c3def56b241b44358fa799b976b3b9ecb81659ce63131d987",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G2__QSR_PROJECTED_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "1292be3e0e4025d305533c5b66c98f4c7735e356680c7189660b15901622d521",
        "sha256": "e864f4845e1ba3d8b8722ee8c581eb19f2b9386d26d6bdd95936f5742ba41f2c",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_PROJECTED_A",
        "path": "runs/G2__QSR_PROJECTED_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "8ea3f118b62fcd9ab95f16265a62a8a8a8d094f8c11b742e64b4b54b1e25f7d0",
        "sha256": "28bc11abb53b9669e669d35674ce897d0c175b233aaad74a3f0272e378a7b80c",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G2__QSR_BYPASS_A__seed42/source_val.npz",
        "root": "PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": "440284e55b10749ccff063c393ee3bca3164c5c2bdeac80bce86a2706c600fa7",
        "sha256": "14e15819c94804067ea002dd9da6c59b20e84613fc4e6945d9915ffe6a21aeac",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "QSR_BYPASS_A",
        "path": "runs/G2__QSR_BYPASS_A__seed3407/source_val.npz",
        "root": "PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": "3d9002fe0a770d0c0c1c9cbdb357a1be355027d988ad2371c8dc2c21551de76b",
        "sha256": "9ef4b344e70442cd0cf5d0a099a1324e1bf93cb6cb38241b7e2bf5d408e200bc",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G1__HierMamba_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "44e436db50dc00078f0702c13a7577ed0fe06409d85ab93cf5f62c830ec93a8c",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G1__HierMamba_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "ed01baf1186b62fa74c3cd72c4ae2bc4d4c216658d9227f53dee964622b2dfca",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G1__HierGRU_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "3a92e83865345eecbe2620441dc04cc85671183f62c393a23d5eb8f4271de1a5",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G1__HierGRU_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "94f34facb9af92836aa7c387f0c8121552bf5a985268e2fd245e8424519d52c0",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G1__Mamba_SSMCarry_A__seed42/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "70a16d102e075118c639114603bfc1e547a42f3aeb7282b6d1082da810867a3b",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G1__Mamba_SSMCarry_A__seed3407/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "e53cac15968271c9305067f41dd6de3e8d3dde82ade8ecd72c9786ac022e3f1d",
        "source": "ISU_ILCC",
        "split": "G1"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G2__HierMamba_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "49754160f0d92611d2e4def3ca25208d0f7395726a1e8e97ab5c181dda9e2084",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierMamba_Flow_A",
        "path": "runs/G2__HierMamba_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "14e03bbc05c7fdea4d03c9271b78b53c7ece243bb41a36bcba94cbdbe5efe88e",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G2__HierGRU_Flow_A__seed42/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "9304313d64a2360658c2c054d43c6f0856e4a13b4f6a3eb664bdf7219823994f",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "HierGRU_Flow_A",
        "path": "runs/G2__HierGRU_Flow_A__seed3407/source_val.npz",
        "root": "V1_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "d73a262c951ebd6b8dd176f7d613444bace29df7d3b71e3107c8d87c08340e3e",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G2__Mamba_SSMCarry_A__seed42/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 42,
        "selected_checkpoint_sha256": null,
        "sha256": "7479d287b1471cbf73eec1b98b0dc68f0f53532d9d3978f9f4e360b8557c9c08",
        "source": "ISU_ILCC",
        "split": "G2"
      },
      {
        "budget": "A",
        "model": "Mamba_SSMCarry_A",
        "path": "runs/G2__Mamba_SSMCarry_A__seed3407/source_val.npz",
        "root": "V2_PRIVATE",
        "seed": 3407,
        "selected_checkpoint_sha256": null,
        "sha256": "5233d41159f7c8f0e36d6f9f963ca56d83072ed54ddc29091534373fd406cdc0",
        "source": "ISU_ILCC",
        "split": "G2"
      }
    ]
  },
  "source_validation_only": true,
  "status": "NOT_APPROVED",
  "test_results_used": false,
  "unit_roster_added_by_driver": true,
  "upstream_gate_sha256": {
    "P2": "45df0ca6024cad05bcc3eeadd8c69dc463874b28d63ca72d37d7b25c1247b2f2"
  }
}
~~~

P2规则：FULL 对 PROJECTED/BYPASS 两G平均方向均正且各至少3/4单元正，对PROJECTED平均相对收益≥2%、绝对≥0.0005，两G近端恶化≤5%。P3还须对应预算FULL超过PROJECTED、旧pooled Mamba/GRU与同信息Ridge的预登记资源门槛且两G方向一致；不额外使用test或CI选路。

## 统一评分与全部支持人口

MAE/RMSE/bias 为真实 SOH 比例，0.01为1个SOH百分点；误差为0.2×(encoded prediction−target)。先电池、再协议组、再来源/G/seed平均风险，不集成预测；RMSE先逐电池开方后同层级平均。near101–200、mid201–500、far501–5000；all保持原主队列，B_joint在同电池近远端都有支持。far人口较少不能直接与near不同人口解释为同一电池改善；逐G/seed与共同支持均保留。

### P1：ISU_ILCC / 预算A

研究标签：QUERY_OBSERVABILITY_NOT_SUPPORTED；最强同信息参考：HierGRU_Flow_A。

额外 C100 正交信息：未达到预登记判据；全程绝对收益 -7.45776702e-05，相对收益 -0.00354662412。方向与各G/seed支持见下表，不能只据总体符号声称稳定。

显式真实状态接口：未达到预登记判据；全程绝对收益 0.00108817706，相对收益 0.0490378688。方向与各G/seed支持见下表，不能只据总体符号声称稳定。

强参考：同预算参考族中全程风险最低者为 HierGRU_Flow_A；完整开发资源门槛通过=否。这是预登记参考族的描述性benchmark，不是按test选模型或授权下一阶段。

保留反例：QSR_FULL_A - QSR_PROJECTED_A 在 all/full 绝对收益为 -7.45776702e-05，即该人口/窗口恶化；支持电池57、组18、点43483。

保留反例：QSR_FULL_A - QSR_PROJECTED_A 在 all/mid 绝对收益为 -3.27570776e-05，即该人口/窗口恶化；支持电池57、组18、点13789。

保留反例：QSR_FULL_A - QSR_PROJECTED_A 在 all/far 绝对收益为 -0.000467742043，即该人口/窗口恶化；支持电池40、组17、点24492。

保留反例：QSR_FULL_A - QSR_PROJECTED_A 在 B_joint/full 绝对收益为 -3.42052446e-06，即该人口/窗口恶化；支持电池40、组17、点39212。

保留反例：QSR_FULL_A - QSR_PROJECTED_A 在 B_joint/far 绝对收益为 -0.000467742043，即该人口/窗口恶化；支持电池40、组17、点24492。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 all/full 绝对收益为 -0.00202869711，即该人口/窗口恶化；支持电池57、组18、点43483。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 all/near 绝对收益为 -0.000328101491，即该人口/窗口恶化；支持电池57、组18、点5202。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 all/mid 绝对收益为 -0.000410656763，即该人口/窗口恶化；支持电池57、组18、点13789。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 all/far 绝对收益为 -0.00283660141，即该人口/窗口恶化；支持电池40、组17、点24492。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 B_joint/full 绝对收益为 -0.00238082776，即该人口/窗口恶化；支持电池40、组17、点39212。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 B_joint/near 绝对收益为 -0.000368027989，即该人口/窗口恶化；支持电池40、组17、点3673。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 B_joint/mid 绝对收益为 -0.000776868916，即该人口/窗口恶化；支持电池40、组17、点11047。

保留反例：QSR_FULL_A - HierGRU_Flow_A 在 B_joint/far 绝对收益为 -0.00283660141，即该人口/窗口恶化；支持电池40、组17、点24492。

| 模型 | 窗口 | 人口 | MAE | RMSE | bias | 电池 | 组 | 评分点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HierGRU_Flow_A | far | B_joint | 0.027426558922243896 | 0.02990472261771326 | 0.010409562360607125 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A | full | B_joint | 0.020229915443241934 | 0.02374977453037689 | -0.002455431930214773 | 40 | 17 | 39212 | COMPLETE |
| HierGRU_Flow_A | mid | B_joint | 0.02078323155989066 | 0.022557464558143774 | -0.009830645917566232 | 40 | 17 | 11047 | COMPLETE |
| HierGRU_Flow_A | near | B_joint | 0.01276004045850284 | 0.015433102756480275 | -0.005137538835194761 | 40 | 17 | 3673 | COMPLETE |
| HierGRU_Flow_A | far | all | 0.027426558922243896 | 0.02990472261771326 | 0.010409562360607125 | 40 | 17 | 24492 | COMPLETE |
| HierGRU_Flow_A | full | all | 0.019073671421851773 | 0.02301722676768957 | 0.0022643941301301175 | 57 | 18 | 43483 | COMPLETE |
| HierGRU_Flow_A | mid | all | 0.021081525051704596 | 0.023299233403621365 | -0.000858430536229852 | 57 | 18 | 13789 | COMPLETE |
| HierGRU_Flow_A | near | all | 0.011525360554255366 | 0.013967352623556858 | -0.003053635481448404 | 57 | 18 | 5202 | COMPLETE |
| HierMamba_Flow_A | far | B_joint | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A | full | B_joint | 0.021165230092451547 | 0.024523394668723296 | -0.006357197324188674 | 40 | 17 | 39212 | COMPLETE |
| HierMamba_Flow_A | mid | B_joint | 0.021820749472205553 | 0.02333832870357179 | -0.013244534396829164 | 40 | 17 | 11047 | COMPLETE |
| HierMamba_Flow_A | near | B_joint | 0.012911018452903872 | 0.01564005192298392 | -0.005821612690442944 | 40 | 17 | 3673 | COMPLETE |
| HierMamba_Flow_A | far | all | 0.027783311553955088 | 0.03022244818793397 | 0.0046660531421855184 | 40 | 17 | 24492 | COMPLETE |
| HierMamba_Flow_A | full | all | 0.01959056322860304 | 0.02339395773352264 | -0.0009896593001772272 | 57 | 18 | 43483 | COMPLETE |
| HierMamba_Flow_A | mid | all | 0.021315083012161277 | 0.02331503645208472 | -0.003966181471858073 | 57 | 18 | 13789 | COMPLETE |
| HierMamba_Flow_A | near | all | 0.011575042393237938 | 0.014039259823326926 | -0.0036946748216499193 | 57 | 18 | 5202 | COMPLETE |
| Mamba_SSMCarry_A | far | B_joint | 0.030653008167602393 | 0.03326466467711982 | 0.009171125781819554 | 40 | 17 | 24492 | COMPLETE |
| Mamba_SSMCarry_A | full | B_joint | 0.02265527616693691 | 0.026319590768351546 | -0.00470013074970552 | 40 | 17 | 39212 | COMPLETE |
| Mamba_SSMCarry_A | mid | B_joint | 0.022193955534598082 | 0.023878024046011317 | -0.012036301712129514 | 40 | 17 | 11047 | COMPLETE |
| Mamba_SSMCarry_A | near | B_joint | 0.013190479427527808 | 0.015878690619892687 | -0.006196583801003658 | 40 | 17 | 3673 | COMPLETE |
| Mamba_SSMCarry_A | far | all | 0.030653008167602393 | 0.03326466467711982 | 0.009171125781819554 | 40 | 17 | 24492 | COMPLETE |
| Mamba_SSMCarry_A | full | all | 0.021100514655667247 | 0.0251709785819111 | 7.503849749799477e-05 | 57 | 18 | 43483 | COMPLETE |
| Mamba_SSMCarry_A | mid | all | 0.02210917102618992 | 0.024203685334715196 | -0.003075081556116922 | 57 | 18 | 13789 | COMPLETE |
| Mamba_SSMCarry_A | near | all | 0.0118938799662102 | 0.01434073021130795 | -0.004103588315395815 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A | far | B_joint | 0.031532818172521626 | 0.034104603559863625 | 0.01027407421091761 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A | full | B_joint | 0.023867640076493325 | 0.027453003470289776 | -0.003321587102344151 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A | mid | B_joint | 0.022483336139559603 | 0.024228420939793615 | -0.011131972020215639 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A | near | B_joint | 0.013527527721994885 | 0.016086074527470323 | -0.0059067074475616915 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A | far | all | 0.031532818172521626 | 0.034104603559863625 | 0.01027407421091761 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A | full | all | 0.02219054559480288 | 0.026169642586538318 | 0.0014477371436549874 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A | mid | all | 0.022132388563089175 | 0.0242842446609103 | -0.0021097296011909966 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A | near | all | 0.012168219353218188 | 0.014474906026439426 | -0.0038099443336615376 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A | far | B_joint | 0.030263160331803807 | 0.03280583862709563 | 0.009067065367097222 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A | full | B_joint | 0.02261074320067704 | 0.026157616340072156 | -0.0041595014924772225 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A | mid | B_joint | 0.02156010047634138 | 0.023311824161844696 | -0.01110968557578986 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A | near | B_joint | 0.013128068447530969 | 0.015705509323836082 | -0.0057953174056687845 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A | far | all | 0.030263160331803807 | 0.03280583862709563 | 0.009067065367097222 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A | full | all | 0.021102368531569077 | 0.025061109930804536 | 0.0006470598733962476 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A | mid | all | 0.021492181814643144 | 0.023634878480672306 | -0.0022444941611045105 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A | near | all | 0.011853462044895232 | 0.014196384530940787 | -0.003737119385331441 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_CFIX_A | far | B_joint | 0.03441728026833531 | 0.03744719835877837 | 0.019193701592308578 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_CFIX_A | full | B_joint | 0.0237873805408946 | 0.028156983900992288 | 0.0020312253971282077 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_CFIX_A | mid | B_joint | 0.021519227396435674 | 0.023389117348073342 | -0.007923996048727585 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_CFIX_A | near | B_joint | 0.013043082213422286 | 0.015630591260912305 | -0.005488515188010175 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_CFIX_A | far | all | 0.03441728026833531 | 0.03744719835877837 | 0.019193701592308578 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_CFIX_A | full | all | 0.022442043044233907 | 0.027186857400936387 | 0.005980846623473526 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_CFIX_A | mid | all | 0.02214237622207077 | 0.024500310179439513 | 0.0007589700279336316 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_CFIX_A | near | all | 0.01179956863858849 | 0.014167997059729142 | -0.00339693716783139 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A | far | B_joint | 0.029795418289004567 | 0.03230677146555683 | 0.007743570591969553 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A | full | B_joint | 0.022607322676217886 | 0.02608801136098681 | -0.005128353575227678 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A | mid | B_joint | 0.021697676102738185 | 0.02344645595052965 | -0.011873658604834653 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A | near | B_joint | 0.013172333778792867 | 0.01575804605865934 | -0.005985179079560639 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A | far | all | 0.029795418289004567 | 0.03230677146555683 | 0.007743570591969553 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A | full | all | 0.02102779086139053 | 0.02491845375547885 | -0.0001876904848371694 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A | mid | all | 0.021459424737060095 | 0.02359995135748347 | -0.0029873498495766775 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A | near | all | 0.011907816803178142 | 0.01426119691704714 | -0.003932923947714489 | 57 | 18 | 5202 | COMPLETE |
| Ridge_RAW_A | far | B_joint | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_A | full | B_joint | 0.022879629234307947 | 0.02664207953681693 | -0.003949152922680603 | 40 | 17 | 39212 | COMPLETE |
| Ridge_RAW_A | mid | B_joint | 0.02318525741680483 | 0.025005819792035956 | -0.011446236207451837 | 40 | 17 | 11047 | COMPLETE |
| Ridge_RAW_A | near | B_joint | 0.012619653435763871 | 0.015488292612944623 | -0.003286084082959641 | 40 | 17 | 3673 | COMPLETE |
| Ridge_RAW_A | far | all | 0.02788561923411519 | 0.030447739045583105 | 0.0019137609991794306 | 40 | 17 | 24492 | COMPLETE |
| Ridge_RAW_A | full | all | 0.021356059099578058 | 0.025364057990829837 | 0.0012839148924479755 | 57 | 18 | 43483 | COMPLETE |
| Ridge_RAW_A | mid | all | 0.022855602709522915 | 0.02491826900148223 | -0.0028053603170703724 | 57 | 18 | 13789 | COMPLETE |
| Ridge_RAW_A | near | all | 0.012174835705870746 | 0.014807238371026057 | -0.00174699795153545 | 57 | 18 | 5202 | COMPLETE |
| Ridge_S_A | far | B_joint | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_A | full | B_joint | 0.03571951500385741 | 0.043633446425503236 | 0.01191149656866279 | 40 | 17 | 39212 | COMPLETE |
| Ridge_S_A | mid | B_joint | 0.03331835927525728 | 0.03531878169497079 | -0.006461751350948293 | 40 | 17 | 11047 | COMPLETE |
| Ridge_S_A | near | B_joint | 0.014463364449038518 | 0.017831422833213623 | -0.0029631793536077367 | 40 | 17 | 3673 | COMPLETE |
| Ridge_S_A | far | all | 0.05290379593478087 | 0.05777691754436213 | 0.03512425583669028 | 40 | 17 | 24492 | COMPLETE |
| Ridge_S_A | full | all | 0.03481081253050594 | 0.04263363364122164 | 0.015921423105279556 | 57 | 18 | 43483 | COMPLETE |
| Ridge_S_A | mid | all | 0.03534293926709092 | 0.037779804924978566 | 0.004238540145044599 | 57 | 18 | 13789 | COMPLETE |
| Ridge_S_A | near | all | 0.01379226208825953 | 0.0169891034529866 | -0.0004977415721138878 | 57 | 18 | 5202 | COMPLETE |

| candidate−baseline | 人口 | 窗口 | 绝对收益 | 相对收益 | 绝对收益CI95 | 改善电池比例 | 改善组比例 | 电池 | 组 | 评分点 | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| QSR_FULL_A - QSR_PROJECTED_A | all | full | -7.457767017854736e-05 | -0.0035466241161586135 | [-0.0003653596460790264, 0.00018924554976247442] | 0.543859649122807 | 0.4444444444444444 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | all | near | 5.4354758282909935e-05 | 0.004564628359784885 | [-3.711664810307478e-05, 0.0001524892484473772] | 0.5614035087719298 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | all | mid | -3.275707758304894e-05 | -0.001526465782956333 | [-0.0003287698985857235, 0.0002096933569478644] | 0.5964912280701754 | 0.6666666666666666 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | all | far | -0.00046774204279924 | -0.01569845532163082 | [-0.0011208099866671026, 0.00014158155278451757] | 0.4 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | B_joint | full | -3.4205244591536954e-06 | -0.0001513016162126959 | [-0.0003542165003418053, 0.0002832555046279102] | 0.6 | 0.5882352941176471 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | B_joint | near | 4.426533126189805e-05 | 0.003360477498160891 | [-5.3464407409298296e-05, 0.0001503612390586815] | 0.525 | 0.47058823529411764 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | B_joint | mid | 0.00013757562639680337 | 0.006340569641900116 | [-0.0001938813978305593, 0.0004079559548716195] | 0.675 | 0.8235294117647058 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - QSR_PROJECTED_A | B_joint | far | -0.00046774204279924 | -0.01569845532163082 | [-0.0011494867403827277, 0.00013639134673920397] | 0.4 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | all | full | 0.0010881770632338028 | 0.049037868788979144 | [-0.00042012952664656435, 0.0027307997455420256] | 0.7192982456140351 | 0.7222222222222222 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | all | near | 0.0003147573083229563 | 0.025867162580341788 | [7.374715383016182e-06, 0.0006402571714306767] | 0.6491228070175439 | 0.7777777777777778 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | all | mid | 0.0006402067484460316 | 0.028926238422983544 | [-0.0008131593809331586, 0.0021052333993290583] | 0.6666666666666666 | 0.6666666666666666 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | all | far | 0.0012696578407178187 | 0.04026464852495251 | [-0.0012064103930667716, 0.0037326881556140044] | 0.575 | 0.5882352941176471 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | B_joint | full | 0.0012568968758162845 | 0.052661129118256336 | [-0.0005947104563862302, 0.0031289785758071035] | 0.675 | 0.6470588235294118 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | B_joint | near | 0.00039945927446391645 | 0.029529362842437314 | [1.3624604754788797e-05, 0.0007693024687973127] | 0.625 | 0.7058823529411765 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | B_joint | mid | 0.0009232356632182213 | 0.041063108138733075 | [-0.0008567088447871324, 0.00283044749998412] | 0.6 | 0.5882352941176471 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - QSR_BYPASS_A | B_joint | far | 0.0012696578407178187 | 0.04026464852495251 | [-0.0012223535886775989, 0.003772266900770327] | 0.575 | 0.5882352941176471 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | all | full | 0.0011627547334123502 | 0.052398654573174275 | [-0.00015813647462287523, 0.0026693496652294116] | 0.7192982456140351 | 0.7222222222222222 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | all | near | 0.00026040255004004635 | 0.0214002182637492 | [-3.518058037016167e-05, 0.0005575038687926682] | 0.6491228070175439 | 0.7777777777777778 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | all | mid | 0.0006729638260290806 | 0.03040629004460015 | [-0.0006516605550677833, 0.0021364740821131377] | 0.5964912280701754 | 0.6111111111111112 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | all | far | 0.0017373998835170587 | 0.05509814803140768 | [-0.00040794171452621477, 0.003916943162731377] | 0.65 | 0.6470588235294118 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | B_joint | full | 0.0012603174002754382 | 0.05280444133715151 | [-0.0003533110559635386, 0.0029809958925217568] | 0.65 | 0.6470588235294118 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | B_joint | near | 0.0003551939432020184 | 0.02625712181128973 | [2.6363850454789228e-05, 0.0007138323301247253] | 0.6 | 0.7058823529411765 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | B_joint | mid | 0.000785660036821418 | 0.03494410402195798 | [-0.0008666547423173059, 0.0025329342867840303] | 0.5 | 0.47058823529411764 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - QSR_BYPASS_A | B_joint | far | 0.0017373998835170587 | 0.05509814803140768 | [-0.0006086526344486621, 0.003952519050912154] | 0.65 | 0.6470588235294118 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | all | full | 0.0013396745126648298 | 0.059694855322409514 | [-0.0005976740015366507, 0.003199903970298317] | 0.6140350877192983 | 0.6666666666666666 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | all | near | -5.389340630674276e-05 | -0.004567404788891478 | [-0.0003197169113859029, 0.00018966594492339552] | 0.45614035087719296 | 0.5555555555555556 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | all | mid | 0.0006501944074276261 | 0.029364256162332496 | [-0.0005585325719849376, 0.0018582944154890801] | 0.6666666666666666 | 0.7777777777777778 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | all | far | 0.0041541199365314994 | 0.12069866950972839 | [0.0006946407062737684, 0.007291983311377231] | 0.65 | 0.7058823529411765 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | B_joint | full | 0.0011766373402175602 | 0.04946477138139351 | [-0.0009607846031007866, 0.003208575740517937] | 0.55 | 0.5882352941176471 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | B_joint | near | -8.498623410868253e-05 | -0.0065158091253327746 | [-0.00037025491522096, 0.0001973286862171528] | 0.475 | 0.47058823529411764 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | B_joint | mid | -4.087307990570735e-05 | -0.0018993748777652371 | [-0.0016433129804279698, 0.0015867836773819654] | 0.6 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - QSR_FULL_CFIX_A | B_joint | far | 0.0041541199365314994 | 0.12069866950972839 | [0.0005740650409862555, 0.007476186619096377] | 0.65 | 0.7058823529411765 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | all | full | -0.0015118053029660357 | -0.07717007853856579 | [-0.0036304563204952265, 0.0002802779873542266] | 0.42105263157894735 | 0.3333333333333333 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | all | near | -0.00027841965165729433 | -0.024053445525171056 | [-0.0010340398525245484, 0.00025619535357754677] | 0.45614035087719296 | 0.3888888888888889 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | all | mid | -0.0001770988024818662 | -0.008308614251270935 | [-0.002203577488100012, 0.0017473726474644025] | 0.49122807017543857 | 0.5 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | all | far | -0.0024798487778487192 | -0.08925677463008187 | [-0.005746873757992408, 0.0002796464242544165] | 0.5 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | B_joint | full | -0.0014455131082254935 | -0.06829659313465376 | [-0.003767144412442745, 0.00044863666443448305] | 0.475 | 0.35294117647058826 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | B_joint | near | -0.00021704999462709637 | -0.016811221780747957 | [-0.0010009519075122473, 0.0004035166194010346] | 0.5 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | B_joint | mid | 0.0002606489958641711 | 0.011945006572582484 | [-0.002159356919678271, 0.002713307459486193] | 0.575 | 0.5294117647058824 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - HierMamba_Flow_A | B_joint | far | -0.0024798487778487192 | -0.08925677463008187 | [-0.005750173297363107, 0.00018872102378053048] | 0.5 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | all | full | -0.002028697109717304 | -0.10636112287187274 | [-0.0046617269294234156, 0.00026037620768497825] | 0.3333333333333333 | 0.2777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | all | near | -0.0003281014906398663 | -0.02846778537602674 | [-0.001104327893918717, 0.00037161882787688363] | 0.3684210526315789 | 0.2777777777777778 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | all | mid | -0.00041065676293854797 | -0.01947946184782032 | [-0.002601603085458455, 0.0014547062148515689] | 0.40350877192982454 | 0.3888888888888889 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | all | far | -0.0028366014095599114 | -0.10342534831299338 | [-0.006535684146200228, 0.0007431274733162792] | 0.425 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | B_joint | full | -0.0023808277574351062 | -0.11768846805686738 | [-0.005005013662419934, 7.548072939224885e-05] | 0.275 | 0.23529411764705882 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | B_joint | near | -0.00036802798902812843 | -0.028842227438462986 | [-0.0011729007241263452, 0.00035073773988665623] | 0.375 | 0.35294117647058826 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | B_joint | mid | -0.0007768689164507209 | -0.037379601637600575 | [-0.0031480805741460503, 0.0013509651523793595] | 0.35 | 0.4117647058823529 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - HierGRU_Flow_A | B_joint | far | -0.0028366014095599114 | -0.10342534831299338 | [-0.0065642016605800615, 0.00045747596279150916] | 0.425 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | all | full | 0.000253690568008981 | 0.011879090932745792 | [-0.003519336572020215, 0.0038985222872506093] | 0.5087719298245614 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | all | near | 0.0003213736609755137 | 0.02639655012515251 | [-0.0019838953231645514, 0.002498598242221288] | 0.543859649122807 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | all | mid | 0.0013634208948797716 | 0.059653683703195216 | [-0.0022085610061085607, 0.005177077993696766] | 0.6491228070175439 | 0.5555555555555556 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | all | far | -0.002377541097688618 | -0.08526047342638678 | [-0.009703346402310522, 0.00473526958836278] | 0.425 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | B_joint | full | 0.0002688860336309065 | 0.011752202401414467 | [-0.00428757863737982, 0.004668065660055019] | 0.475 | 0.5294117647058824 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | B_joint | near | -0.0005084150117670976 | -0.0402875573687514 | [-0.0030762032579373178, 0.001853485704261621] | 0.5 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | B_joint | mid | 0.0016251569404634493 | 0.07009441004892723 | [-0.002691390333841317, 0.006066495175898877] | 0.675 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - Ridge_RAW_A | B_joint | far | -0.002377541097688618 | -0.08526047342638678 | [-0.00949427613184983, 0.005271355198622281] | 0.425 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | all | full | 0.013708443998936864 | 0.3937984494594509 | [0.007681221033678318, 0.01984856513045943] | 0.7719298245614035 | 0.7777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | all | near | 0.0019388000433642975 | 0.14057157781352445 | [-0.00022569274466851004, 0.004561250623145702] | 0.5263157894736842 | 0.6666666666666666 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | all | mid | 0.013850757452447779 | 0.39189602618435065 | [0.00487244961731084, 0.024243978466834324] | 0.7719298245614035 | 0.7222222222222222 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | all | far | 0.02264063560297706 | 0.42795862192739725 | [0.009004519890052545, 0.035320790955613524] | 0.8 | 0.8823529411764706 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | B_joint | full | 0.013108771803180368 | 0.36699187549900186 | [0.005244328328718431, 0.020922826941414948] | 0.725 | 0.7058823529411765 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | B_joint | near | 0.001335296001507549 | 0.09232264084974472 | [-0.0012610890920186188, 0.004217226876949485] | 0.525 | 0.5882352941176471 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | B_joint | mid | 0.0117582587989159 | 0.35290629714914445 | [0.0005339510153380374, 0.02385777047966517] | 0.725 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - Ridge_S_A | B_joint | far | 0.02264063560297706 | 0.42795862192739725 | [0.00841020886453393, 0.03656655430263166] | 0.8 | 0.8823529411764706 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | all | full | -1.85387590182981e-06 | -8.785927414959474e-05 | [-0.0013780497745795655, 0.0009638874384367359] | 0.6491228070175439 | 0.6111111111111112 | 57 | 18 | 43483 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | all | near | 4.041792131496795e-05 | 0.00339821163739611 | [-0.00014850425375340478, 0.00021888975975258582] | 0.5087719298245614 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | all | mid | 0.000616989211546775 | 0.02790648327863159 | [-0.0007628094819673695, 0.0019243286807702124] | 0.631578947368421 | 0.6666666666666666 | 57 | 18 | 13789 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | all | far | 0.0003898478357985853 | 0.012718093887131805 | [-0.0012861947881303583, 0.0018637719203897637] | 0.625 | 0.6470588235294118 | 40 | 17 | 24492 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | B_joint | full | 4.453296625987063e-05 | 0.0019656774842083807 | [-0.0014670830581239452, 0.0011246629648095099] | 0.65 | 0.6470588235294118 | 40 | 17 | 39212 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | B_joint | near | 6.241097999683948e-05 | 0.0047315171779572455 | [-0.00013160606973855173, 0.0002490135773616684] | 0.55 | 0.5294117647058824 | 40 | 17 | 3673 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | B_joint | mid | 0.0006338550582567007 | 0.028559805721363466 | [-0.0007754021342072687, 0.0019790629675756266] | 0.625 | 0.5882352941176471 | 40 | 17 | 11047 | COMPLETE |
| QSR_FULL_A - Mamba_SSMCarry_A | B_joint | far | 0.0003898478357985853 | 0.012718093887131805 | [-0.0012189515898491064, 0.0018596490646542061] | 0.625 | 0.6470588235294118 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | all | full | -0.0014372276327874883 | -0.07336326250636203 | [-0.0037391261981436644, 0.0003370443622019315] | 0.47368421052631576 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | all | near | -0.00033277440994020427 | -0.028749303772278956 | [-0.0011253204062976801, 0.00022911580408824022] | 0.42105263157894735 | 0.4444444444444444 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | all | mid | -0.00014434172489881728 | -0.006771811529725847 | [-0.0020570558839867535, 0.001731669682623231] | 0.5263157894736842 | 0.6111111111111112 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | all | far | -0.0020121067350494792 | -0.072421414961351 | [-0.005104820093851367, 0.0006019655874715482] | 0.525 | 0.5294117647058824 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | B_joint | full | -0.0014420925837663398 | -0.06813498258545526 | [-0.003809114297906728, 0.0004676952893864222] | 0.5 | 0.47058823529411764 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | B_joint | near | -0.0002613153258889944 | -0.020239714383664356 | [-0.0010835979017684743, 0.0003977320849377693] | 0.425 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | B_joint | mid | 0.00012307336946736774 | 0.005640199005269455 | [-0.0021684611202843936, 0.0023879941359037345] | 0.575 | 0.5882352941176471 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - HierMamba_Flow_A | B_joint | far | -0.0020121067350494792 | -0.072421414961351 | [-0.00514465823553395, 0.0004673129304604871] | 0.525 | 0.5294117647058824 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | all | full | -0.0019541194395387568 | -0.10245114306100596 | [-0.004691120709369787, 0.00045566965944948565] | 0.3684210526315789 | 0.2777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | all | near | -0.00038245624892277626 | -0.033183885842214864 | [-0.001180539540121512, 0.0003111290394009573] | 0.40350877192982454 | 0.3888888888888889 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | all | mid | -0.00037789968535549903 | -0.017925633199147663 | [-0.002563227333479331, 0.0015558877083548105] | 0.40350877192982454 | 0.3888888888888889 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | all | far | -0.0023688593667606714 | -0.08637100168039834 | [-0.006219153611700377, 0.0011126165102876321] | 0.4 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | B_joint | full | -0.0023774072329759526 | -0.11751938556768196 | [-0.005097609382848531, 1.530729457475904e-06] | 0.325 | 0.23529411764705882 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | B_joint | near | -0.0004122933202900265 | -0.032311286287128406 | [-0.001268955682073798, 0.0003439576605858616] | 0.425 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | B_joint | mid | -0.0009144445428475242 | -0.04399915096034926 | [-0.003408735387720169, 0.0012628927438825635] | 0.325 | 0.29411764705882354 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - HierGRU_Flow_A | B_joint | far | -0.0023688593667606714 | -0.08637100168039834 | [-0.006014810617984822, 0.0011611614400053847] | 0.4 | 0.4117647058823529 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | all | full | 0.00032826823818752834 | 0.015371199183187037 | [-0.0033962236386408484, 0.0038608457548886463] | 0.5087719298245614 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | all | near | 0.00026701890269260377 | 0.02193203334677004 | [-0.002128066014675215, 0.0022954982762905854] | 0.543859649122807 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | all | mid | 0.0013961779724628205 | 0.0610869024198209 | [-0.0020877469300565545, 0.0049911843783906245] | 0.6491228070175439 | 0.5555555555555556 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | all | far | -0.001909799054889378 | -0.06848687988082887 | [-0.008699302807999637, 0.004845243666384652] | 0.425 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | B_joint | full | 0.0002723065580900602 | 0.011901703270686625 | [-0.0044407828909013, 0.004465510278495548] | 0.475 | 0.5294117647058824 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | B_joint | near | -0.0005526803430289957 | -0.04379520767683758 | [-0.0030538657203675245, 0.0018624221692556144] | 0.5 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | B_joint | mid | 0.001487581314066646 | 0.06416065551156819 | [-0.002967399886768487, 0.005786282300957503] | 0.675 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - Ridge_RAW_A | B_joint | far | -0.001909799054889378 | -0.06848687988082887 | [-0.008750553174673728, 0.005012486630163365] | 0.425 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | all | full | 0.013783021669115412 | 0.3959408203137133 | [0.008023198222371311, 0.019886748844325435] | 0.7719298245614035 | 0.7777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | all | near | 0.0018844452850813875 | 0.13663061744494365 | [-0.0002514738218511725, 0.004205778315940175] | 0.5087719298245614 | 0.6666666666666666 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | all | mid | 0.013883514530030828 | 0.3928228613107531 | [0.00464858750060539, 0.023754635914968153] | 0.7543859649122807 | 0.7222222222222222 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | all | far | 0.0231083776457763 | 0.4367999920887344 | [0.00906781752741428, 0.03670190014676219] | 0.8 | 0.8235294117647058 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | B_joint | full | 0.013112192327639521 | 0.3670876361625715 | [0.004816335352821321, 0.020918211859664] | 0.725 | 0.7058823529411765 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | B_joint | near | 0.001291030670245651 | 0.08926212671986392 | [-0.0013243181255812753, 0.004093958897335557] | 0.525 | 0.5882352941176471 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | B_joint | mid | 0.011620683172519096 | 0.3487771734651049 | [0.0004773299380786602, 0.024167086701094548] | 0.7 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - Ridge_S_A | B_joint | far | 0.0231083776457763 | 0.4367999920887344 | [0.00914010992559749, 0.036283807943007985] | 0.8 | 0.8235294117647058 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | all | full | 7.272379427671755e-05 | 0.0034465412556743086 | [-0.0014597297147473202, 0.001158102034966783] | 0.5964912280701754 | 0.7222222222222222 | 57 | 18 | 43483 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | all | near | -1.3936836967941985e-05 | -0.0011717653959461255 | [-0.00022626768250737038, 0.00018851239048028117] | 0.43859649122807015 | 0.3888888888888889 | 57 | 18 | 5202 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | all | mid | 0.0006497462891298239 | 0.029388089149075387 | [-0.0006930243961082237, 0.0018887738627112118] | 0.5789473684210527 | 0.6111111111111112 | 57 | 18 | 13789 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | all | far | 0.0008575898785978253 | 0.027977348060221525 | [-0.0011511221031663633, 0.002593465681649278] | 0.675 | 0.7058823529411765 | 40 | 17 | 24492 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | B_joint | full | 4.795349071902433e-05 | 0.0021166588465166276 | [-0.0015054536949919441, 0.0011699904556379663] | 0.7 | 0.6470588235294118 | 40 | 17 | 39212 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | B_joint | near | 1.8145648734941427e-05 | 0.0013756625628839883 | [-0.00021225045240303163, 0.0002310425897361751] | 0.55 | 0.47058823529411764 | 40 | 17 | 3673 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | B_joint | mid | 0.0004962794318598973 | 0.022361017669259044 | [-0.0008667143800960302, 0.0018523305903813477] | 0.625 | 0.5882352941176471 | 40 | 17 | 11047 | COMPLETE |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | B_joint | far | 0.0008575898785978253 | 0.027977348060221525 | [-0.001301925353833912, 0.00255934340921666] | 0.675 | 0.7058823529411765 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | all | full | -0.0025999823661998385 | -0.13271606006731626 | [-0.006275328848861452, -0.00011514985981776444] | 0.3157894736842105 | 0.2777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | all | near | -0.0005931769599802506 | -0.05124620194279207 | [-0.001339256552521116, 4.510654435977099e-05] | 0.3684210526315789 | 0.2777777777777778 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | all | mid | -0.0008173055509278979 | -0.03834400037107929 | [-0.00360886648404181, 0.0019913070525692106] | 0.3684210526315789 | 0.4444444444444444 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | all | far | -0.003749506618566538 | -0.13495535301056572 | [-0.008359706940224523, 0.00022213727312260653] | 0.35 | 0.29411764705882354 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | B_joint | full | -0.002702409984041778 | -0.12768157833566743 | [-0.006392293523270793, 5.0518676033459586e-05] | 0.4 | 0.29411764705882354 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | B_joint | near | -0.0006165092690910128 | -0.04775063031161195 | [-0.0014043417938957787, 1.6200828605851893e-06] | 0.375 | 0.23529411764705882 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | B_joint | mid | -0.0006625866673540502 | -0.030364982110171242 | [-0.003656609460994703, 0.0022288188405390056] | 0.475 | 0.47058823529411764 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A - HierMamba_Flow_A | B_joint | far | -0.003749506618566538 | -0.13495535301056572 | [-0.008535044757002702, 0.0002708906168520002] | 0.35 | 0.29411764705882354 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | all | full | -0.003116874172951107 | -0.16341238684547416 | [-0.006872524196508772, -6.16618047537074e-05] | 0.3333333333333333 | 0.2222222222222222 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | all | near | -0.0006428587989628226 | -0.05577776035175471 | [-0.0015916551756242762, 0.00010478267431761786] | 0.2982456140350877 | 0.2222222222222222 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | all | mid | -0.0010508635113845796 | -0.049847603947400836 | [-0.0038453722342215906, 0.0017427199995009555] | 0.3508771929824561 | 0.3333333333333333 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | all | far | -0.00410625925027773 | -0.1497183537285609 | [-0.009102916457597641, 0.00035540733223904267] | 0.425 | 0.35294117647058826 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | B_joint | full | -0.0036377246332513907 | -0.1798190725738609 | [-0.00748607669562529, -0.00024992745774729004] | 0.3 | 0.23529411764705882 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | B_joint | near | -0.0007674872634920449 | -0.06014771395028128 | [-0.0016850620173021198, 1.798486367012941e-05] | 0.25 | 0.23529411764705882 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | B_joint | mid | -0.0017001045796689422 | -0.08180174362056168 | [-0.004817979225096144, 0.0014827646663821022] | 0.35 | 0.35294117647058826 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A - HierGRU_Flow_A | B_joint | far | -0.00410625925027773 | -0.1497183537285609 | [-0.009026237691237669, 0.0003591889900858375] | 0.425 | 0.35294117647058826 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | all | full | -0.0008344864952248218 | -0.03907492910250043 | [-0.005389397372520501, 0.0031740751744321837] | 0.5087719298245614 | 0.4444444444444444 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | all | near | 6.616352652557417e-06 | 0.0005434449229870913 | [-0.0023912037420200784, 0.0020486862581702093] | 0.543859649122807 | 0.5 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | all | mid | 0.0007232141464337399 | 0.031642751041188195 | [-0.0038466350030917826, 0.005105058845131685] | 0.6140350877192983 | 0.5555555555555556 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | all | far | -0.0036471989384064367 | -0.1307913913543101 | [-0.011223587548179502, 0.0037615695016115017] | 0.425 | 0.35294117647058826 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | B_joint | full | -0.000988010842185378 | -0.04318299182505363 | [-0.005917257102623119, 0.0036686868051374853] | 0.475 | 0.4117647058823529 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | B_joint | near | -0.0009078742862310141 | -0.07194130099152443 | [-0.003412021029061417, 0.0014297583895897473] | 0.5 | 0.4117647058823529 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | B_joint | mid | 0.000701921277245228 | 0.030274465563469254 | [-0.004423896788373151, 0.005692177961443226] | 0.625 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A - Ridge_RAW_A | B_joint | far | -0.0036471989384064367 | -0.1307913913543101 | [-0.010784832779913482, 0.0034544521354662127] | 0.425 | 0.35294117647058826 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | all | full | 0.012620266935703062 | 0.3625387061747978 | [0.006973411716347825, 0.018669186629974157] | 0.7543859649122807 | 0.7777777777777778 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | all | near | 0.0016240427350413412 | 0.11775028089292074 | [-0.0007029922698157546, 0.004185216620768973] | 0.5087719298245614 | 0.6666666666666666 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | all | mid | 0.013210550704001747 | 0.3737818918842034 | [0.0035923460794373718, 0.023738875322205633] | 0.7192982456140351 | 0.7222222222222222 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | all | far | 0.02137097776225924 | 0.4039592506481976 | [0.007130458768591013, 0.03472635085293355] | 0.8 | 0.8235294117647058 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | B_joint | full | 0.011851874927364083 | 0.3318039152010933 | [0.0033690971404830667, 0.01993455748529707] | 0.7 | 0.7058823529411765 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | B_joint | near | 0.0009358367270436325 | 0.06470394425453645 | [-0.001524172266144519, 0.0037379580980343727] | 0.525 | 0.5882352941176471 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | B_joint | mid | 0.010835023135697678 | 0.32519677953481735 | [-0.0006562710751649721, 0.02309655262270133] | 0.65 | 0.6470588235294118 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A - Ridge_S_A | B_joint | far | 0.02137097776225924 | 0.4039592506481976 | [0.007682521486101157, 0.03500917544606153] | 0.8 | 0.8235294117647058 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | all | full | -0.0010900309391356326 | -0.05165897405459106 | [-0.004045227164886017, 0.0009748898904713613] | 0.49122807017543857 | 0.5 | 57 | 18 | 43483 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | all | near | -0.00027433938700798834 | -0.0230655923708134 | [-0.0006385364546817024, 5.2746708596265173e-05] | 0.3684210526315789 | 0.2777777777777778 | 57 | 18 | 5202 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | all | mid | -2.321753689925668e-05 | -0.0010501314984516525 | [-0.0025130745108750425, 0.0023735384477871742] | 0.47368421052631576 | 0.4444444444444444 | 57 | 18 | 13789 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | all | far | -0.0008798100049192334 | -0.028702240253506907 | [-0.004449419373261894, 0.0021666929972892217] | 0.45 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | B_joint | full | -0.0012123639095564138 | -0.05351353479970977 | [-0.004376725407816462, 0.0009915581458344483] | 0.525 | 0.4117647058823529 | 40 | 17 | 39212 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | B_joint | near | -0.00033704829446707697 | -0.025552391504714805 | [-0.0007614643546965222, 5.55447327185734e-05] | 0.4 | 0.29411764705882354 | 40 | 17 | 3673 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | B_joint | mid | -0.00028938060496152065 | -0.013038712477836868 | [-0.0027851809407695963, 0.0022971589142778996] | 0.5 | 0.47058823529411764 | 40 | 17 | 11047 | COMPLETE |
| QSR_BYPASS_A - Mamba_SSMCarry_A | B_joint | far | -0.0008798100049192334 | -0.028702240253506907 | [-0.004160520005032182, 0.0020441227747022483] | 0.45 | 0.47058823529411764 | 40 | 17 | 24492 | COMPLETE |

正收益=baseline MAE−candidate MAE；所有 full/near/mid/far 与 all/B_joint 比较保留。CI来自已保存的配对协议组 bootstrap，先平均配对种子风险，再在G内重采样组；种子不是独立电池，区间不涵盖重训/选模不确定性，也不是事后门槛。

| 比较 | 分解 | 值 | 候选MAE | 对照MAE | 绝对收益 | 相对收益 |
| --- | --- | --- | --- | --- | --- | --- |
| QSR_FULL_A - QSR_PROJECTED_A | G | G1 | 0.019256882 | 0.0193639907 | 0.000107108641 | 0.00553133096 |
| QSR_FULL_A - QSR_PROJECTED_A | G | G2 | 0.022947855 | 0.0226915911 | -0.000256263981 | -0.0112933457 |
| QSR_FULL_A - QSR_PROJECTED_A | seed | 3407 | 0.0208973786 | 0.0209531025 | 5.57239318e-05 | 0.00265945971 |
| QSR_FULL_A - QSR_PROJECTED_A | seed | 42 | 0.0213073585 | 0.0211024792 | -0.000204879272 | -0.00970877734 |
| QSR_FULL_A - QSR_BYPASS_A | G | G1 | 0.019256882 | 0.0217436043 | 0.00248672226 | 0.114365688 |
| QSR_FULL_A - QSR_BYPASS_A | G | G2 | 0.022947855 | 0.0226374869 | -0.000310368131 | -0.0137103616 |
| QSR_FULL_A - QSR_BYPASS_A | seed | 3407 | 0.0208973786 | 0.0208350926 | -6.22859453e-05 | -0.00298947293 |
| QSR_FULL_A - QSR_BYPASS_A | seed | 42 | 0.0213073585 | 0.0235459986 | 0.00223864007 | 0.0950751808 |
| QSR_PROJECTED_A - QSR_BYPASS_A | G | G1 | 0.0193639907 | 0.0217436043 | 0.00237961362 | 0.109439704 |
| QSR_PROJECTED_A - QSR_BYPASS_A | G | G2 | 0.0226915911 | 0.0226374869 | -5.41041496e-05 | -0.00239002456 |
| QSR_PROJECTED_A - QSR_BYPASS_A | seed | 3407 | 0.0209531025 | 0.0208350926 | -0.000118009877 | -0.0056639958 |
| QSR_PROJECTED_A - QSR_BYPASS_A | seed | 42 | 0.0211024792 | 0.0235459986 | 0.00244351934 | 0.103776416 |
| QSR_FULL_A - QSR_FULL_CFIX_A | G | G1 | 0.019256882 | 0.0204904789 | 0.00123359689 | 0.0602034189 |
| QSR_FULL_A - QSR_FULL_CFIX_A | G | G2 | 0.022947855 | 0.0243936072 | 0.00144575214 | 0.059267665 |
| QSR_FULL_A - QSR_FULL_CFIX_A | seed | 3407 | 0.0208973786 | 0.0225282735 | 0.00163089498 | 0.0723932517 |
| QSR_FULL_A - QSR_FULL_CFIX_A | seed | 42 | 0.0213073585 | 0.0223558126 | 0.00104845405 | 0.0468984989 |
| QSR_FULL_A - HierMamba_Flow_A | G | G1 | 0.019256882 | 0.0174786167 | -0.00177826537 | -0.10173948 |
| QSR_FULL_A - HierMamba_Flow_A | G | G2 | 0.022947855 | 0.0217025098 | -0.00124534524 | -0.0573825447 |
| QSR_FULL_A - HierMamba_Flow_A | seed | 3407 | 0.0208973786 | 0.0183344517 | -0.00256292683 | -0.139787482 |
| QSR_FULL_A - HierMamba_Flow_A | seed | 42 | 0.0213073585 | 0.0208466747 | -0.000460683772 | -0.0220986693 |
| QSR_FULL_A - HierGRU_Flow_A | G | G1 | 0.019256882 | 0.0172406353 | -0.00201624676 | -0.116947359 |
| QSR_FULL_A - HierGRU_Flow_A | G | G2 | 0.022947855 | 0.0209067076 | -0.00204114746 | -0.0976312246 |
| QSR_FULL_A - HierGRU_Flow_A | seed | 3407 | 0.0208973786 | 0.0193309857 | -0.00156639282 | -0.0810301574 |
| QSR_FULL_A - HierGRU_Flow_A | seed | 42 | 0.0213073585 | 0.0188163571 | -0.0024910014 | -0.132384892 |
| QSR_FULL_A - Ridge_RAW_A | G | G1 | 0.019256882 | 0.0180621773 | -0.00119470468 | -0.0661440013 |
| QSR_FULL_A - Ridge_RAW_A | G | G2 | 0.022947855 | 0.0246499409 | 0.00170208582 | 0.0690503003 |
| QSR_FULL_A - Ridge_RAW_A | seed | 3407 | 0.0208973786 | 0.0213560591 | 0.000458680546 | 0.021477771 |
| QSR_FULL_A - Ridge_RAW_A | seed | 42 | 0.0213073585 | 0.0213560591 | 4.87005896e-05 | 0.00228041088 |
| QSR_FULL_A - Ridge_S_A | G | G1 | 0.019256882 | 0.0313496925 | 0.0120928105 | 0.385739366 |
| QSR_FULL_A - Ridge_S_A | G | G2 | 0.022947855 | 0.0382719325 | 0.0153240775 | 0.400399888 |
| QSR_FULL_A - Ridge_S_A | seed | 3407 | 0.0208973786 | 0.0348108125 | 0.013913434 | 0.399687136 |
| QSR_FULL_A - Ridge_S_A | seed | 42 | 0.0213073585 | 0.0348108125 | 0.013503454 | 0.387909762 |
| QSR_FULL_A - Mamba_SSMCarry_A | G | G1 | 0.019256882 | 0.0186518088 | -0.000605073224 | -0.0324404582 |
| QSR_FULL_A - Mamba_SSMCarry_A | G | G2 | 0.022947855 | 0.0235492205 | 0.000601365473 | 0.0255365341 |
| QSR_FULL_A - Mamba_SSMCarry_A | seed | 3407 | 0.0208973786 | 0.0202026073 | -0.000694771289 | -0.0343901795 |
| QSR_FULL_A - Mamba_SSMCarry_A | seed | 42 | 0.0213073585 | 0.021998422 | 0.000691063538 | 0.0314142322 |
| QSR_PROJECTED_A - HierMamba_Flow_A | G | G1 | 0.0193639907 | 0.0174786167 | -0.00188537401 | -0.107867461 |
| QSR_PROJECTED_A - HierMamba_Flow_A | G | G2 | 0.0226915911 | 0.0217025098 | -0.000989081258 | -0.0455745104 |
| QSR_PROJECTED_A - HierMamba_Flow_A | seed | 3407 | 0.0209531025 | 0.0183344517 | -0.00261865077 | -0.142826784 |
| QSR_PROJECTED_A - HierMamba_Flow_A | seed | 42 | 0.0211024792 | 0.0208466747 | -0.000255804499 | -0.0122707579 |
| QSR_PROJECTED_A - HierGRU_Flow_A | G | G1 | 0.0193639907 | 0.0172406353 | -0.0021233554 | -0.123159928 |
| QSR_PROJECTED_A - HierGRU_Flow_A | G | G2 | 0.0226915911 | 0.0209067076 | -0.00178488348 | -0.0853737239 |
| QSR_PROJECTED_A - HierGRU_Flow_A | seed | 3407 | 0.0209531025 | 0.0193309857 | -0.00162211675 | -0.0839127798 |
| QSR_PROJECTED_A - HierGRU_Flow_A | seed | 42 | 0.0211024792 | 0.0188163571 | -0.00228612213 | -0.121496532 |
| QSR_PROJECTED_A - Ridge_RAW_A | G | G1 | 0.0193639907 | 0.0180621773 | -0.00130181332 | -0.0720739974 |
| QSR_PROJECTED_A - Ridge_RAW_A | G | G2 | 0.0226915911 | 0.0246499409 | 0.0019583498 | 0.0794464299 |
| QSR_PROJECTED_A - Ridge_RAW_A | seed | 3407 | 0.0209531025 | 0.0213560591 | 0.000402956615 | 0.0188684913 |
| QSR_PROJECTED_A - Ridge_RAW_A | seed | 42 | 0.0211024792 | 0.0213560591 | 0.000253579862 | 0.0118739071 |
| QSR_PROJECTED_A - Ridge_S_A | G | G1 | 0.0193639907 | 0.0313496925 | 0.0119857019 | 0.382322788 |
| QSR_PROJECTED_A - Ridge_S_A | G | G2 | 0.0226915911 | 0.0382719325 | 0.0155803415 | 0.40709576 |
| QSR_PROJECTED_A - Ridge_S_A | seed | 3407 | 0.0209531025 | 0.0348108125 | 0.01385771 | 0.398086371 |
| QSR_PROJECTED_A - Ridge_S_A | seed | 42 | 0.0211024792 | 0.0348108125 | 0.0137083333 | 0.393795269 |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | G | G1 | 0.0193639907 | 0.0186518088 | -0.000712181865 | -0.0381829919 |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | G | G2 | 0.0226915911 | 0.0235492205 | 0.000857629454 | 0.036418592 |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | seed | 3407 | 0.0209531025 | 0.0202026073 | -0.000750495221 | -0.0371484339 |
| QSR_PROJECTED_A - Mamba_SSMCarry_A | seed | 42 | 0.0211024792 | 0.021998422 | 0.00089594281 | 0.0407275944 |
| QSR_BYPASS_A - HierMamba_Flow_A | G | G1 | 0.0217436043 | 0.0174786167 | -0.00426498762 | -0.244011738 |
| QSR_BYPASS_A - HierMamba_Flow_A | G | G2 | 0.0226374869 | 0.0217025098 | -0.000934977108 | -0.0430815199 |
| QSR_BYPASS_A - HierMamba_Flow_A | seed | 3407 | 0.0208350926 | 0.0183344517 | -0.00250064089 | -0.136390274 |
| QSR_BYPASS_A - HierMamba_Flow_A | seed | 42 | 0.0235459986 | 0.0208466747 | -0.00269932384 | -0.129484624 |
| QSR_BYPASS_A - HierGRU_Flow_A | G | G1 | 0.0217436043 | 0.0172406353 | -0.00450296902 | -0.261183474 |
| QSR_BYPASS_A - HierGRU_Flow_A | G | G2 | 0.0226374869 | 0.0209067076 | -0.00173077933 | -0.0827858392 |
| QSR_BYPASS_A - HierGRU_Flow_A | seed | 3407 | 0.0208350926 | 0.0193309857 | -0.00150410687 | -0.0778080794 |
| QSR_BYPASS_A - HierGRU_Flow_A | seed | 42 | 0.0235459986 | 0.0188163571 | -0.00472964147 | -0.251357978 |
| QSR_BYPASS_A - Ridge_RAW_A | G | G1 | 0.0217436043 | 0.0180621773 | -0.00368142694 | -0.203819665 |
| QSR_BYPASS_A - Ridge_RAW_A | G | G2 | 0.0226374869 | 0.0246499409 | 0.00201245395 | 0.0816413297 |
| QSR_BYPASS_A - Ridge_RAW_A | seed | 3407 | 0.0208350926 | 0.0213560591 | 0.000520966492 | 0.0243943178 |
| QSR_BYPASS_A - Ridge_RAW_A | seed | 42 | 0.0235459986 | 0.0213560591 | -0.00218993948 | -0.102544176 |
| QSR_BYPASS_A - Ridge_S_A | G | G1 | 0.0217436043 | 0.0313496925 | 0.00960608825 | 0.306417303 |
| QSR_BYPASS_A - Ridge_S_A | G | G2 | 0.0226374869 | 0.0382719325 | 0.0156344456 | 0.408509437 |
| QSR_BYPASS_A - Ridge_S_A | seed | 3407 | 0.0208350926 | 0.0348108125 | 0.0139757199 | 0.401476407 |
| QSR_BYPASS_A - Ridge_S_A | seed | 42 | 0.0235459986 | 0.0348108125 | 0.0112648139 | 0.323601006 |
| QSR_BYPASS_A - Mamba_SSMCarry_A | G | G1 | 0.0217436043 | 0.0186518088 | -0.00309179548 | -0.165763842 |
| QSR_BYPASS_A - Mamba_SSMCarry_A | G | G2 | 0.0226374869 | 0.0235492205 | 0.000911733604 | 0.0387160842 |
| QSR_BYPASS_A - Mamba_SSMCarry_A | seed | 3407 | 0.0208350926 | 0.0202026073 | -0.000632485344 | -0.0313071148 |
| QSR_BYPASS_A - Mamba_SSMCarry_A | seed | 42 | 0.0235459986 | 0.021998422 | -0.00154757653 | -0.0703494337 |

逐协议组的正负例与支持完整保留于 [P1 PAIRED_PROTOCOL_GROUPS](../../results/mamba_query_observability_20261029/P1/PAIRED_PROTOCOL_GROUPS.csv)，不以某个最好组或种子代替主结果。

三层判定及预登记资源逐项结果：

~~~json
{
  "CFIX_is_frozen_intervention_not_retrained_control": true,
  "CI_is_extra_gate": false,
  "Mamba_specific_necessity_established": false,
  "additional_training_authorized": false,
  "budget": "A",
  "development_resource_pass": false,
  "execution_flags": {
    "CFIX_new_fits": 0,
    "complete_units": 12,
    "critical_semantic_failure": false,
    "effective_successful_updates": 5050,
    "new_neural_units": 12,
    "readout_failures": []
  },
  "explicit_state_increment": {
    "CI": {
      "all_arms_paired": true,
      "baseline": "QSR_BYPASS_A",
      "candidate": "QSR_FULL_A",
      "candidate_minus_baseline_ci95": [
        -0.0027307997455420256,
        0.00042012952664656435
      ],
      "gain_abs_ci95": [
        -0.00042012952664656435,
        0.0027307997455420256
      ],
      "gain_rel_ci95": [
        -0.024153533718113556,
        0.10854811431360191
      ],
      "interval_unstable": false,
      "new_blind_test": false,
      "population": "all",
      "resamples": 2000,
      "sampling_unit": "protocol_pair_within_source_G",
      "scope": "G",
      "seed": 20261029,
      "seed_risks_averaged_before_resampling": true,
      "subset": "all",
      "support": [
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G1"
        },
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G2"
        }
      ],
      "training_selection_uncertainty_included": false,
      "window": "full"
    },
    "checks": {
      "complete_matched_support": true,
      "full_positive_at_least_3_of_4_split_seed": false,
      "full_positive_each_G": false,
      "near_worsening_at_most_5_percent_each_G": true
    },
    "comparison": {
      "CI_is_gate": false,
      "baseline": "QSR_BYPASS_A",
      "candidate": "QSR_FULL_A",
      "full": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_BYPASS_A",
        "baseline_mae": 0.02219054559480288,
        "baseline_model_seed_count": 2,
        "batteries": 57,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.0208350926078663,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": -6.228594527039888e-05,
            "gain_rel": -0.0029894729264069984
          },
          "42": {
            "baseline_mae": 0.02354599858173946,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": 0.0022386400717380045,
            "gain_rel": 0.0950751807771758
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.021743604286975804,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": 0.00248672225747356,
            "gain_rel": 0.11436568770537649
          },
          "G2": {
            "baseline_mae": 0.022637486902629955,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.00031036813100595445,
            "gain_rel": -0.013710361593622692
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.018205227437825808,
            "candidate_mae": 0.018099099910096866,
            "gain_abs": 0.0001061275277289414,
            "gain_rel": 0.005829508479989409
          },
          "G1/42": {
            "baseline_mae": 0.0252819811361258,
            "candidate_mae": 0.020414664148907618,
            "gain_abs": 0.004867316987218182,
            "gain_rel": 0.19252118578093552
          },
          "G2/3407": {
            "baseline_mae": 0.02346495777790679,
            "candidate_mae": 0.023695657196176532,
            "gain_abs": -0.00023069941826974263,
            "gain_rel": -0.009831657080029163
          },
          "G2/42": {
            "baseline_mae": 0.02181001602735312,
            "candidate_mae": 0.02220005287109529,
            "gain_abs": -0.00039003684374216974,
            "gain_rel": -0.01788338180279205
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 0.0010881770632338028,
        "gain_rel": 0.049037868788979144,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.0522566995701736,
            "batteries": 1,
            "candidate_mae": 0.03980349557904547,
            "gain_abs": 0.012453203991128127,
            "gain_rel": 0.23830827613606131,
            "points": 1653,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.009985906014288306,
            "batteries": 2,
            "candidate_mae": 0.008498237511305472,
            "gain_abs": 0.0014876685029828335,
            "gain_rel": 0.14897681801272786,
            "points": 773,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.02068565667645027,
            "batteries": 4,
            "candidate_mae": 0.0199004837422552,
            "gain_abs": 0.0007851729341950726,
            "gain_rel": 0.03795736081653904,
            "points": 1600,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.018495819409631298,
            "batteries": 3,
            "candidate_mae": 0.01852403291255379,
            "gain_abs": -2.8213502922491e-05,
            "gain_rel": -0.0015253989184063632,
            "points": 1473,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.0138787713387548,
            "batteries": 3,
            "candidate_mae": 0.0165438566055404,
            "gain_abs": -0.0026650852667856016,
            "gain_rel": -0.19202602317855555,
            "points": 1118,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.016482794677377077,
            "batteries": 4,
            "candidate_mae": 0.016315874037983347,
            "gain_abs": 0.0001669206393937299,
            "gain_rel": 0.01012696224523329,
            "points": 850,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.014948056302881173,
            "batteries": 3,
            "candidate_mae": 0.0088099203634382,
            "gain_abs": 0.0061381359394429725,
            "gain_rel": 0.4106310422619878,
            "points": 1757,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.03313080559916305,
            "batteries": 2,
            "candidate_mae": 0.030622833551157035,
            "gain_abs": 0.0025079720480060165,
            "gain_rel": 0.07569909643456943,
            "points": 5252,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.015827928994062684,
            "batteries": 7,
            "candidate_mae": 0.014293203962241246,
            "gain_abs": 0.0015347250318214385,
            "gain_rel": 0.09696309810317819,
            "points": 7772,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.012972953051725536,
            "batteries": 3,
            "candidate_mae": 0.012628388590604216,
            "gain_abs": 0.0003445644611213203,
            "gain_rel": 0.02656021799720378,
            "points": 767,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.012509343518201734,
            "batteries": 4,
            "candidate_mae": 0.012026549617165795,
            "gain_abs": 0.000482793901035939,
            "gain_rel": 0.0385946632877616,
            "points": 1513,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.008632274196134774,
            "batteries": 2,
            "candidate_mae": 0.015090001892200477,
            "gain_abs": -0.006457727696065703,
            "gain_rel": -0.7480911228419094,
            "points": 1209,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03263609582569764,
            "batteries": 4,
            "candidate_mae": 0.03248154120204363,
            "gain_abs": 0.00015455462365401157,
            "gain_rel": 0.0047356958528205866,
            "points": 1342,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.062296907066148134,
            "batteries": 2,
            "candidate_mae": 0.06016380131310771,
            "gain_abs": 0.002133105753040425,
            "gain_rel": 0.034240957593214855,
            "points": 2647,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.03648744309558208,
            "batteries": 3,
            "candidate_mae": 0.034735456569407075,
            "gain_abs": 0.0017519865261750034,
            "gain_rel": 0.048016149599343534,
            "points": 4456,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.009129640472422892,
            "batteries": 3,
            "candidate_mae": 0.009973613585107073,
            "gain_abs": -0.000843973112684181,
            "gain_rel": -0.09244319261349852,
            "points": 2664,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.017001111295850916,
            "batteries": 4,
            "candidate_mae": 0.014917345129883141,
            "gain_abs": 0.002083766165967775,
            "gain_rel": 0.12256646813883947,
            "points": 1445,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.012071613601905892,
            "batteries": 3,
            "candidate_mae": 0.014513997403204089,
            "gain_abs": -0.0024423838012981973,
            "gain_rel": -0.20232455095419793,
            "points": 5192,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.07987654014401294,
            "batteries": 1,
            "candidate_mae": 0.05591579231295448,
            "gain_abs": 0.023960747831058456,
            "gain_rel": 0.29997227956867645,
            "points": 1653,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.009604359475070705,
            "batteries": 2,
            "candidate_mae": 0.007234473677025947,
            "gain_abs": 0.0023698857980447574,
            "gain_rel": 0.2467510513528869,
            "points": 773,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.01883334288959199,
            "batteries": 4,
            "candidate_mae": 0.01724950793402524,
            "gain_abs": 0.00158383495556675,
            "gain_rel": 0.08409738859700985,
            "points": 1600,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.018889669484153267,
            "batteries": 3,
            "candidate_mae": 0.0190549661036333,
            "gain_abs": -0.00016529661948003205,
            "gain_rel": -0.008750635876329177,
            "points": 1473,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.012083766997228068,
            "batteries": 3,
            "candidate_mae": 0.017342536950234962,
            "gain_abs": -0.005258769953006894,
            "gain_rel": -0.4351929290107314,
            "points": 1118,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.016480967023696932,
            "batteries": 4,
            "candidate_mae": 0.016087789445551406,
            "gain_abs": 0.000393177578145526,
            "gain_rel": 0.02385646288717167,
            "points": 850,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.02155028315842734,
            "batteries": 3,
            "candidate_mae": 0.00926358583938527,
            "gain_abs": 0.012286697319042071,
            "gain_rel": 0.5701408760486425,
            "points": 1757,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.03579814553610709,
            "batteries": 2,
            "candidate_mae": 0.03007218605628268,
            "gain_abs": 0.005725959479824412,
            "gain_rel": 0.15995128781319234,
            "points": 5252,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.014420755516843891,
            "batteries": 7,
            "candidate_mae": 0.011511139021075251,
            "gain_abs": 0.00290961649576864,
            "gain_rel": 0.20176588476034543,
            "points": 7772,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.02463685899633426,
            "batteries": 1,
            "candidate_mae": 0.02369119884513646,
            "gain_abs": 0.0009456601511977983,
            "gain_rel": 0.03838395760346333,
            "points": 1653,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.010367452553505907,
            "batteries": 2,
            "candidate_mae": 0.009762001345584997,
            "gain_abs": 0.0006054512079209096,
            "gain_rel": 0.05839922630908664,
            "points": 773,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.022537970463308552,
            "batteries": 4,
            "candidate_mae": 0.02255145955048516,
            "gain_abs": -1.3489087176608155e-05,
            "gain_rel": -0.0005985049629277032,
            "points": 1600,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.018101969335109328,
            "batteries": 3,
            "candidate_mae": 0.017993099721474278,
            "gain_abs": 0.00010886961363505004,
            "gain_rel": 0.006014241413164593,
            "points": 1473,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.01567377568028153,
            "batteries": 3,
            "candidate_mae": 0.01574517626084584,
            "gain_abs": -7.140058056431114e-05,
            "gain_rel": -0.004555416768796621,
            "points": 1118,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.01648462233105722,
            "batteries": 4,
            "candidate_mae": 0.016543958630415287,
            "gain_abs": -5.9336299358066225e-05,
            "gain_rel": -0.003599494011232271,
            "points": 850,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.008345829447335007,
            "batteries": 3,
            "candidate_mae": 0.008356254887491131,
            "gain_abs": -1.042544015612476e-05,
            "gain_rel": -0.0012491796318044597,
            "points": 1757,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.03046346566221901,
            "batteries": 2,
            "candidate_mae": 0.03117348104603139,
            "gain_abs": -0.000710015383812379,
            "gain_rel": -0.02330711126846427,
            "points": 5252,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.017235102471281478,
            "batteries": 7,
            "candidate_mae": 0.01707526890340724,
            "gain_abs": 0.0001598335678742388,
            "gain_rel": 0.009273723097415082,
            "points": 7772,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.011820820073732231,
            "batteries": 3,
            "candidate_mae": 0.010736910877956479,
            "gain_abs": 0.0010839091957757525,
            "gain_rel": 0.09169492378827197,
            "points": 767,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.010313135354711884,
            "batteries": 4,
            "candidate_mae": 0.009036013907308061,
            "gain_abs": 0.0012771214474038232,
            "gain_rel": 0.12383445028871162,
            "points": 1513,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.004920999522455571,
            "batteries": 2,
            "candidate_mae": 0.01689378497274866,
            "gain_abs": -0.01197278545029309,
            "gain_rel": -2.432998701921981,
            "points": 1209,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03254184295775413,
            "batteries": 4,
            "candidate_mae": 0.0323461485450893,
            "gain_abs": 0.00019569441266482912,
            "gain_rel": 0.006013624149034212,
            "points": 1342,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.05965477754966124,
            "batteries": 2,
            "candidate_mae": 0.055118979698920906,
            "gain_abs": 0.0045357978507403335,
            "gain_rel": 0.07603410886855433,
            "points": 2647,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.037387828187348766,
            "batteries": 3,
            "candidate_mae": 0.03380301150716842,
            "gain_abs": 0.003584816680180347,
            "gain_rel": 0.09588191809957476,
            "points": 4456,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.00833221365142636,
            "batteries": 3,
            "candidate_mae": 0.009754743446464556,
            "gain_abs": -0.0014225297950381955,
            "gain_rel": -0.1707265145313068,
            "points": 2664,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.019696705827445846,
            "batteries": 4,
            "candidate_mae": 0.015754824072507553,
            "gain_abs": 0.003941881754938294,
            "gain_rel": 0.20012898549998062,
            "points": 1445,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.011621821121642074,
            "batteries": 3,
            "candidate_mae": 0.016356058811693674,
            "gain_abs": -0.0047342376900516,
            "gain_rel": -0.40735764563055743,
            "points": 5192,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.014125086029718839,
            "batteries": 3,
            "candidate_mae": 0.014519866303251952,
            "gain_abs": -0.00039478027353311365,
            "gain_rel": -0.027948875688438676,
            "points": 767,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.014705551681691586,
            "batteries": 4,
            "candidate_mae": 0.015017085327023531,
            "gain_abs": -0.0003115336453319451,
            "gain_rel": -0.02118476423565969,
            "points": 1513,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.012343548869813979,
            "batteries": 2,
            "candidate_mae": 0.013286218811652293,
            "gain_abs": -0.0009426699418383141,
            "gain_rel": -0.07636944219045494,
            "points": 1209,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03273034869364115,
            "batteries": 4,
            "candidate_mae": 0.03261693385899796,
            "gain_abs": 0.00011341483464319402,
            "gain_rel": 0.0034651276008320756,
            "points": 1342,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.06493903658263503,
            "batteries": 2,
            "candidate_mae": 0.06520862292729451,
            "gain_abs": -0.0002695863446594837,
            "gain_rel": -0.004151375795611545,
            "points": 2647,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.0355870580038154,
            "batteries": 3,
            "candidate_mae": 0.03566790163164573,
            "gain_abs": -8.084362783033344e-05,
            "gain_rel": -0.0022717142794345616,
            "points": 4456,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.009927067293419424,
            "batteries": 3,
            "candidate_mae": 0.01019248372374959,
            "gain_abs": -0.00026541643033016656,
            "gain_rel": -0.02673664058932179,
            "points": 2664,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.014305516764255986,
            "batteries": 4,
            "candidate_mae": 0.014079866187258728,
            "gain_abs": 0.00022565057699725811,
            "gain_rel": 0.015773675339088244,
            "points": 1445,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.012521406082169707,
            "batteries": 3,
            "candidate_mae": 0.012671935994714502,
            "gain_abs": -0.00015052991254479488,
            "gain_rel": -0.012021805822522377,
            "points": 5192,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.7222222222222222,
        "improved_groups": 13,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 43483,
        "population": "all",
        "positive_split_seed_count": 2,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 18,
        "window": "full"
      },
      "individual_cell_errors_reconstructed": false,
      "issues": [],
      "near": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_BYPASS_A",
        "baseline_mae": 0.012168219353218188,
        "baseline_model_seed_count": 2,
        "batteries": 57,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.01193677342982145,
            "candidate_mae": 0.011925156435556214,
            "gain_abs": 1.1616994265236866e-05,
            "gain_rel": 0.0009732105860545459
          },
          "42": {
            "baseline_mae": 0.012399665276614926,
            "candidate_mae": 0.011781767654234252,
            "gain_abs": 0.000617897622380674,
            "gain_rel": 0.049831798568465736
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.010173203521374309,
            "candidate_mae": 0.009844964768242884,
            "gain_abs": 0.0003282387531314251,
            "gain_rel": 0.03226503356998435
          },
          "G2": {
            "baseline_mae": 0.014163235185062066,
            "candidate_mae": 0.013861959321547582,
            "gain_abs": 0.00030127586351448403,
            "gain_rel": 0.021271684016956737
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.00988487260462822,
            "candidate_mae": 0.009855464197214116,
            "gain_abs": 2.9408407414104054e-05,
            "gain_rel": 0.00297509220304313
          },
          "G1/42": {
            "baseline_mae": 0.010461534438120397,
            "candidate_mae": 0.00983446533927165,
            "gain_abs": 0.0006270690988487478,
            "gain_rel": 0.059940451619008586
          },
          "G2/3407": {
            "baseline_mae": 0.013988674255014679,
            "candidate_mae": 0.013994848673898311,
            "gain_abs": -6.174418883632057e-06,
            "gain_rel": -0.000441386994297808
          },
          "G2/42": {
            "baseline_mae": 0.014337796115109455,
            "candidate_mae": 0.013729069969196853,
            "gain_abs": 0.0006087261459126019,
            "gain_rel": 0.042456047012072805
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.011853462044895232,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 0.0003147573083229563,
        "gain_rel": 0.025867162580341788,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.015397736216649641,
            "batteries": 1,
            "candidate_mae": 0.013961302200559914,
            "gain_abs": 0.001436434016089727,
            "gain_rel": 0.09328864944033166,
            "points": 90,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.0073622110008568905,
            "batteries": 2,
            "candidate_mae": 0.006963507220328351,
            "gain_abs": 0.0003987037805285396,
            "gain_rel": 0.05415544059822985,
            "points": 186,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.009792610238907234,
            "batteries": 4,
            "candidate_mae": 0.009325521496181256,
            "gain_abs": 0.00046708874272597886,
            "gain_rel": 0.04769808369071796,
            "points": 338,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.008035820683841278,
            "batteries": 3,
            "candidate_mae": 0.007998892416805948,
            "gain_abs": 3.692826703532992e-05,
            "gain_rel": 0.004595456828645595,
            "points": 285,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.006778683155826068,
            "batteries": 3,
            "candidate_mae": 0.007802256897916271,
            "gain_abs": -0.0010235737420902034,
            "gain_rel": -0.15099890621240697,
            "points": 276,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.00786755513257826,
            "batteries": 4,
            "candidate_mae": 0.00779595192063975,
            "gain_abs": 7.160321193850922e-05,
            "gain_rel": 0.009101075331777725,
            "points": 377,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.004985006071302808,
            "batteries": 3,
            "candidate_mae": 0.003921843592223006,
            "gain_abs": 0.0010631624790798013,
            "gain_rel": 0.21327205300713883,
            "points": 272,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.022284788870421686,
            "batteries": 2,
            "candidate_mae": 0.022254350841179153,
            "gain_abs": 3.0438029242532694e-05,
            "gain_rel": 0.0013658657221084422,
            "points": 184,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.009054420321984915,
            "batteries": 7,
            "candidate_mae": 0.008581056328352293,
            "gain_abs": 0.0004733639936326216,
            "gain_rel": 0.05227987842393984,
            "points": 653,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.0051825417672191655,
            "batteries": 3,
            "candidate_mae": 0.004959741799580881,
            "gain_abs": 0.0002227999676382847,
            "gain_rel": 0.042990481822558296,
            "points": 277,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.0032431321807116177,
            "batteries": 4,
            "candidate_mae": 0.003304672998702812,
            "gain_abs": -6.154081799119443e-05,
            "gain_rel": -0.018975735357690836,
            "points": 353,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0025274056110864617,
            "batteries": 2,
            "candidate_mae": 0.003624364431724483,
            "gain_abs": -0.0010969588206380214,
            "gain_rel": -0.4340256331734854,
            "points": 187,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.015301713502516886,
            "batteries": 4,
            "candidate_mae": 0.014517894023615866,
            "gain_abs": 0.0007838194789010194,
            "gain_rel": 0.05122429450610833,
            "points": 340,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.04079346942488925,
            "batteries": 2,
            "candidate_mae": 0.03917612585345112,
            "gain_abs": 0.0016173435714381262,
            "gain_rel": 0.039647119851280395,
            "points": 181,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.02948894261418073,
            "batteries": 3,
            "candidate_mae": 0.029263120579481054,
            "gain_abs": 0.00022582203469967768,
            "gain_rel": 0.007657854594999405,
            "points": 275,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008507255999266446,
            "batteries": 3,
            "candidate_mae": 0.008553566039309256,
            "gain_abs": -4.631004004281014e-05,
            "gain_rel": -0.005443593098268503,
            "points": 279,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.007461023121537301,
            "batteries": 4,
            "candidate_mae": 0.006452181758191513,
            "gain_abs": 0.0010088413633457883,
            "gain_rel": 0.1352148823173627,
            "points": 370,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.014963632444150742,
            "batteries": 3,
            "candidate_mae": 0.014905966409871262,
            "gain_abs": 5.7666034279479916e-05,
            "gain_rel": 0.003853745706111718,
            "points": 279,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.017594972584876436,
            "batteries": 1,
            "candidate_mae": 0.01478408756204623,
            "gain_abs": 0.0028108850228302056,
            "gain_rel": 0.15975501008999984,
            "points": 90,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.007009664163365457,
            "batteries": 2,
            "candidate_mae": 0.006365741281117309,
            "gain_abs": 0.0006439228822481477,
            "gain_rel": 0.09186215876268022,
            "points": 186,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.008801160303558228,
            "batteries": 4,
            "candidate_mae": 0.007918892045392216,
            "gain_abs": 0.0008822682581660114,
            "gain_rel": 0.10024453909893205,
            "points": 338,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.008444249495064709,
            "batteries": 3,
            "candidate_mae": 0.008428783188967705,
            "gain_abs": 1.5466306097004084e-05,
            "gain_rel": 0.0018315785323542912,
            "points": 285,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.0062842691780162436,
            "batteries": 3,
            "candidate_mae": 0.008329173923328015,
            "gain_abs": -0.0020449047453117717,
            "gain_rel": -0.32540056566407094,
            "points": 276,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.00788762983111864,
            "batteries": 4,
            "candidate_mae": 0.007716690459463046,
            "gain_abs": 0.00017093937165559361,
            "gain_rel": 0.021671829854539543,
            "points": 377,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.006135649274092267,
            "batteries": 3,
            "candidate_mae": 0.003993061993871481,
            "gain_abs": 0.0021425872802207863,
            "gain_rel": 0.3492030239192199,
            "points": 272,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.022286619167622566,
            "batteries": 2,
            "candidate_mae": 0.022237008578215436,
            "gain_abs": 4.9610589407129285e-05,
            "gain_rel": 0.0022260258065163285,
            "points": 184,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.009709595945369026,
            "batteries": 7,
            "candidate_mae": 0.008736749021043407,
            "gain_abs": 0.000972846924325619,
            "gain_rel": 0.10019437778866756,
            "points": 653,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.013200499848422845,
            "batteries": 1,
            "candidate_mae": 0.013138516839073596,
            "gain_abs": 6.198300934924864e-05,
            "gain_rel": 0.004695504720349978,
            "points": 90,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.007714757838348324,
            "batteries": 2,
            "candidate_mae": 0.007561273159539392,
            "gain_abs": 0.00015348467880893155,
            "gain_rel": 0.01989494447200841,
            "points": 186,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.010784060174256241,
            "batteries": 4,
            "candidate_mae": 0.010732150946970297,
            "gain_abs": 5.190922728594456e-05,
            "gain_rel": 0.004813514246689991,
            "points": 338,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.007627391872617847,
            "batteries": 3,
            "candidate_mae": 0.00756900164464419,
            "gain_abs": 5.8390227973656623e-05,
            "gain_rel": 0.007655333428360504,
            "points": 285,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.007273097133635893,
            "batteries": 3,
            "candidate_mae": 0.007275339872504528,
            "gain_abs": -2.2427388686350677e-06,
            "gain_rel": -0.00030836091247332214,
            "points": 276,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.007847480434037877,
            "batteries": 4,
            "candidate_mae": 0.007875213381816454,
            "gain_abs": -2.7732947778576905e-05,
            "gain_rel": -0.00353399387379002,
            "points": 377,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.003834362868513349,
            "batteries": 3,
            "candidate_mae": 0.0038506251905745313,
            "gain_abs": -1.626232206118237e-05,
            "gain_rel": -0.004241205806243258,
            "points": 272,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.02228295857322081,
            "batteries": 2,
            "candidate_mae": 0.022271693104142874,
            "gain_abs": 1.1265469077936102e-05,
            "gain_rel": 0.0005055643325332349,
            "points": 184,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.008399244698600802,
            "batteries": 7,
            "candidate_mae": 0.008425363635661178,
            "gain_abs": -2.6118937060375796e-05,
            "gain_rel": -0.003109676881389924,
            "points": 653,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.005282001577602491,
            "batteries": 3,
            "candidate_mae": 0.004720720588633222,
            "gain_abs": 0.0005612809889692684,
            "gain_rel": 0.10626293474604276,
            "points": 277,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.003340451214730231,
            "batteries": 4,
            "candidate_mae": 0.003446255862679196,
            "gain_abs": -0.00010580464794896502,
            "gain_rel": -0.03167375936592136,
            "points": 353,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0017608979889920636,
            "batteries": 2,
            "candidate_mae": 0.0037082277830762607,
            "gain_abs": -0.001947329794084197,
            "gain_rel": -1.1058731432812,
            "points": 187,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.01642509835285781,
            "batteries": 4,
            "candidate_mae": 0.015071383366940335,
            "gain_abs": 0.0013537149859174768,
            "gain_rel": 0.08241746605322112,
            "points": 340,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.04078237461094809,
            "batteries": 2,
            "candidate_mae": 0.03754877967915562,
            "gain_abs": 0.003233594931792469,
            "gain_rel": 0.07928903019110628,
            "points": 181,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029445538615731084,
            "batteries": 3,
            "candidate_mae": 0.02898208907038285,
            "gain_abs": 0.00046344954534823304,
            "gain_rel": 0.015739211002261586,
            "points": 275,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.00828322173150449,
            "batteries": 3,
            "candidate_mae": 0.008326786969785886,
            "gain_abs": -4.356523828139697e-05,
            "gain_rel": -0.005259455764138306,
            "points": 279,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.008740399241349697,
            "batteries": 4,
            "candidate_mae": 0.006900871361229333,
            "gain_abs": 0.0018395278801203634,
            "gain_rel": 0.21046268360577802,
            "points": 370,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.01498018170226914,
            "batteries": 3,
            "candidate_mae": 0.014856515040888979,
            "gain_abs": 0.00012366666138016215,
            "gain_rel": 0.008255351225908668,
            "points": 279,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.005083081956835841,
            "batteries": 3,
            "candidate_mae": 0.0051987630105285385,
            "gain_abs": -0.00011568105369269728,
            "gain_rel": -0.022758054006413734,
            "points": 277,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.003145813146693004,
            "batteries": 4,
            "candidate_mae": 0.0031630901347264283,
            "gain_abs": -1.727698803342427e-05,
            "gain_rel": -0.00549205792835677,
            "points": 353,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0032939132331808595,
            "batteries": 2,
            "candidate_mae": 0.0035405010803727056,
            "gain_abs": -0.0002465878471918461,
            "gain_rel": -0.07486167052242651,
            "points": 187,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.01417832865217596,
            "batteries": 4,
            "candidate_mae": 0.0139644046802914,
            "gain_abs": 0.00021392397188456022,
            "gain_rel": 0.015088095157938741,
            "points": 340,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.040804564238830415,
            "batteries": 2,
            "candidate_mae": 0.04080347202774662,
            "gain_abs": 1.092211083797423e-06,
            "gain_rel": 2.6766885130905376e-05,
            "points": 181,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029532346612630378,
            "batteries": 3,
            "candidate_mae": 0.029544152088579256,
            "gain_abs": -1.180547594887768e-05,
            "gain_rel": -0.00039974730432795075,
            "points": 275,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008731290267028404,
            "batteries": 3,
            "candidate_mae": 0.008780345108832625,
            "gain_abs": -4.905484180422158e-05,
            "gain_rel": -0.005618280953213212,
            "points": 279,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.006181647001724905,
            "batteries": 4,
            "candidate_mae": 0.006003492155153692,
            "gain_abs": 0.00017815484657121312,
            "gain_rel": 0.028819964407786697,
            "points": 370,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.014947083186032342,
            "batteries": 3,
            "candidate_mae": 0.014955417778853545,
            "gain_abs": -8.334592821202316e-06,
            "gain_rel": -0.000557606639199732,
            "points": 279,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.7777777777777778,
        "improved_groups": 14,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 5202,
        "population": "all",
        "positive_split_seed_count": 3,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 18,
        "window": "near"
      },
      "no_stage_route": true,
      "population": "all",
      "scope": "fixed_development_test_benchmark_not_stage_authorization",
      "source_validation_only": false,
      "status": "COMPLETE",
      "test_results_used": true
    },
    "paired": {
      "baseline": "QSR_BYPASS_A",
      "baseline_mae": 0.02219054559480288,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.0208350926078663,
          "candidate_mae": 0.020897378553136697,
          "gain_abs": -6.228594527039888e-05,
          "gain_rel": -0.0029894729264069984
        },
        "42": {
          "baseline_mae": 0.02354599858173946,
          "candidate_mae": 0.021307358510001456,
          "gain_abs": 0.0022386400717380045,
          "gain_rel": 0.0950751807771758
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.02219054559480288,
          "candidate_mae": 0.021102368531569077,
          "gain_abs": 0.0010881770632338028,
          "gain_rel": 0.049037868788979144
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.021743604286975804,
          "candidate_mae": 0.019256882029502244,
          "gain_abs": 0.00248672225747356,
          "gain_rel": 0.11436568770537649
        },
        "G2": {
          "baseline_mae": 0.022637486902629955,
          "candidate_mae": 0.02294785503363591,
          "gain_abs": -0.00031036813100595445,
          "gain_rel": -0.013710361593622692
        }
      },
      "candidate": "QSR_FULL_A",
      "candidate_mae": 0.021102368531569077,
      "candidate_minus_baseline": -0.0010881770632338028,
      "contrast": "QSR_FULL_A - QSR_BYPASS_A",
      "deterministic_baseline_reused_across_seeds": false,
      "frozen_intervention_comparison": false,
      "gain_abs": 0.0010881770632338028,
      "gain_rel": 0.049037868788979144,
      "improved_batteries": 41,
      "improved_battery_fraction": 0.7192982456140351,
      "improved_battery_fraction_by_seed": {
        "3407": 0.47368421052631576,
        "42": 0.6842105263157895
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.8275862068965517,
        "G2": 0.6071428571428571
      },
      "improved_group_fraction": 0.7222222222222222,
      "improved_groups": 13,
      "information_budget_match": true,
      "missing": [],
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "full"
    },
    "pass": false
  },
  "external_scope": "ISU_EXPOSED_DEVELOPMENT_ONLY",
  "extra_state_predictive_value_supported": false,
  "finding": "QUERY_OBSERVABILITY_NOT_SUPPORTED",
  "generic_query_head_positive_comparisons": [],
  "main_followup_decision": "不晋级当前固定C到query C架构假设；保留正负对照，关闭本轮支线，不继续调整basis/谱/seed。",
  "novelty": "NOVELTY_NOT_YET_ESTABLISHED",
  "orthogonal_increment": {
    "CI": {
      "all_arms_paired": true,
      "baseline": "QSR_PROJECTED_A",
      "candidate": "QSR_FULL_A",
      "candidate_minus_baseline_ci95": [
        -0.00018924554976247442,
        0.0003653596460790264
      ],
      "gain_abs_ci95": [
        -0.0003653596460790264,
        0.00018924554976247442
      ],
      "gain_rel_ci95": [
        -0.02014781511191872,
        0.007385953550527718
      ],
      "interval_unstable": false,
      "new_blind_test": false,
      "population": "all",
      "resamples": 2000,
      "sampling_unit": "protocol_pair_within_source_G",
      "scope": "G",
      "seed": 20261029,
      "seed_risks_averaged_before_resampling": true,
      "subset": "all",
      "support": [
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G1"
        },
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G2"
        }
      ],
      "training_selection_uncertainty_included": false,
      "window": "full"
    },
    "checks": {
      "complete_matched_support": true,
      "full_absolute_gain_at_least_0_0005": false,
      "full_positive_at_least_3_of_4_split_seed": true,
      "full_positive_each_G": false,
      "full_relative_gain_at_least_2_percent": false,
      "near_worsening_at_most_5_percent_each_G": true
    },
    "comparison": {
      "CI_is_gate": false,
      "baseline": "QSR_PROJECTED_A",
      "candidate": "QSR_FULL_A",
      "full": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_PROJECTED_A",
        "baseline_mae": 0.02102779086139053,
        "baseline_model_seed_count": 2,
        "batteries": 57,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.020953102484941463,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": 5.572393180476587e-05,
            "gain_rel": 0.0026594597074496933
          },
          "42": {
            "baseline_mae": 0.021102479237839596,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": -0.00020487927216186058,
            "gain_rel": -0.009708777336194904
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.019363990670522406,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": 0.00010710864102016215,
            "gain_rel": 0.005531330955618177
          },
          "G2": {
            "baseline_mae": 0.022691591052258653,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.00025626398137725687,
            "gain_rel": -0.01129334566214779
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.018101376004504142,
            "candidate_mae": 0.018099099910096866,
            "gain_abs": 2.276094407276108e-06,
            "gain_rel": 0.00012574151306009833
          },
          "G1/42": {
            "baseline_mae": 0.02062660533654067,
            "candidate_mae": 0.020414664148907618,
            "gain_abs": 0.00021194118763305167,
            "gain_rel": 0.01027513660997776
          },
          "G2/3407": {
            "baseline_mae": 0.02380482896537878,
            "candidate_mae": 0.023695657196176532,
            "gain_abs": 0.00010917176920224869,
            "gain_rel": 0.004586118613203468
          },
          "G2/42": {
            "baseline_mae": 0.02157835313913852,
            "candidate_mae": 0.02220005287109529,
            "gain_abs": -0.0006216997319567694,
            "gain_rel": -0.02881126877236701
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": -7.457767017854736e-05,
        "gain_rel": -0.0035466241161586135,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.04038803290922766,
            "batteries": 1,
            "candidate_mae": 0.03980349557904547,
            "gain_abs": 0.0005845373301821902,
            "gain_rel": 0.014473032927747216,
            "points": 1653,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.008191079406284727,
            "batteries": 2,
            "candidate_mae": 0.008498237511305472,
            "gain_abs": -0.00030715810502074566,
            "gain_rel": -0.03749909990923468,
            "points": 773,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.020053014066910825,
            "batteries": 4,
            "candidate_mae": 0.0199004837422552,
            "gain_abs": 0.00015253032465562671,
            "gain_rel": 0.0076063540446677635,
            "points": 1600,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.018844087997437243,
            "batteries": 3,
            "candidate_mae": 0.01852403291255379,
            "gain_abs": 0.0003200550848834541,
            "gain_rel": 0.016984376475368875,
            "points": 1473,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.016730231479860806,
            "batteries": 3,
            "candidate_mae": 0.0165438566055404,
            "gain_abs": 0.00018637487432040384,
            "gain_rel": 0.011140005716283997,
            "points": 1118,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.016290528696803752,
            "batteries": 4,
            "candidate_mae": 0.016315874037983347,
            "gain_abs": -2.5345341179594527e-05,
            "gain_rel": -0.0015558329414175093,
            "points": 850,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.008789059941845347,
            "batteries": 3,
            "candidate_mae": 0.0088099203634382,
            "gain_abs": -2.086042159285366e-05,
            "gain_rel": -0.0023734531031624545,
            "points": 1757,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.030448749655443027,
            "batteries": 2,
            "candidate_mae": 0.030622833551157035,
            "gain_abs": -0.0001740838957140084,
            "gain_rel": -0.005717275674171702,
            "points": 5252,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.01454113188088827,
            "batteries": 7,
            "candidate_mae": 0.014293203962241246,
            "gain_abs": 0.000247927918647025,
            "gain_rel": 0.017050111413464457,
            "points": 7772,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.011903084851932151,
            "batteries": 3,
            "candidate_mae": 0.012628388590604216,
            "gain_abs": -0.0007253037386720645,
            "gain_rel": -0.060934097983375346,
            "points": 767,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.011888299652821146,
            "batteries": 4,
            "candidate_mae": 0.012026549617165795,
            "gain_abs": -0.00013824996434464928,
            "gain_rel": -0.011629078033193919,
            "points": 1513,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.012946293829832464,
            "batteries": 2,
            "candidate_mae": 0.015090001892200477,
            "gain_abs": -0.002143708062368013,
            "gain_rel": -0.16558469091966796,
            "points": 1209,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03246527116651361,
            "batteries": 4,
            "candidate_mae": 0.03248154120204363,
            "gain_abs": -1.6270035530015214e-05,
            "gain_rel": -0.0005011519985946393,
            "points": 1342,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.060971891379291904,
            "batteries": 2,
            "candidate_mae": 0.06016380131310771,
            "gain_abs": 0.0008080900661841944,
            "gain_rel": 0.013253485301239137,
            "points": 2647,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.03518901333818687,
            "batteries": 3,
            "candidate_mae": 0.034735456569407075,
            "gain_abs": 0.00045355676877979756,
            "gain_rel": 0.012889158454681676,
            "points": 4456,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.00938387321181452,
            "batteries": 3,
            "candidate_mae": 0.009973613585107073,
            "gain_abs": -0.0005897403732925532,
            "gain_rel": -0.06284615744275572,
            "points": 2664,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.015356691578898645,
            "batteries": 4,
            "candidate_mae": 0.014917345129883141,
            "gain_abs": 0.0004393464490155038,
            "gain_rel": 0.02860944668701961,
            "points": 1445,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.014119900461036533,
            "batteries": 3,
            "candidate_mae": 0.014513997403204089,
            "gain_abs": -0.0003940969421675558,
            "gain_rel": -0.027910745068993596,
            "points": 5192,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.05672035331561784,
            "batteries": 1,
            "candidate_mae": 0.05591579231295448,
            "gain_abs": 0.0008045610026633579,
            "gain_rel": 0.014184696597117697,
            "points": 1653,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.007032043800608447,
            "batteries": 2,
            "candidate_mae": 0.007234473677025947,
            "gain_abs": -0.0002024298764175007,
            "gain_rel": -0.028786776953804737,
            "points": 773,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.017429007392247717,
            "batteries": 4,
            "candidate_mae": 0.01724950793402524,
            "gain_abs": 0.00017949945822247695,
            "gain_rel": 0.010298891622612822,
            "points": 1600,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.019330610313329107,
            "batteries": 3,
            "candidate_mae": 0.0190549661036333,
            "gain_abs": 0.00027564420969580783,
            "gain_rel": 0.014259467509194051,
            "points": 1473,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.017454916689259515,
            "batteries": 3,
            "candidate_mae": 0.017342536950234962,
            "gain_abs": 0.00011237973902455262,
            "gain_rel": 0.006438285614602957,
            "points": 1118,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.016079189529775172,
            "batteries": 4,
            "candidate_mae": 0.016087789445551406,
            "gain_abs": -8.599915776234118e-06,
            "gain_rel": -0.0005348475904403601,
            "points": 850,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.009204722028709807,
            "batteries": 3,
            "candidate_mae": 0.00926358583938527,
            "gain_abs": -5.88638106754618e-05,
            "gain_rel": -0.006394957989156412,
            "points": 1757,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.030789733920375553,
            "batteries": 2,
            "candidate_mae": 0.03007218605628268,
            "gain_abs": 0.0007175478640928726,
            "gain_rel": 0.023304776389055603,
            "points": 5252,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.011598871038942889,
            "batteries": 7,
            "candidate_mae": 0.011511139021075251,
            "gain_abs": 8.773201786763801e-05,
            "gain_rel": 0.007563841133596553,
            "points": 7772,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.024055712502837483,
            "batteries": 1,
            "candidate_mae": 0.02369119884513646,
            "gain_abs": 0.00036451365770102245,
            "gain_rel": 0.015152893835841544,
            "points": 1653,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.009350115011961008,
            "batteries": 2,
            "candidate_mae": 0.009762001345584997,
            "gain_abs": -0.00041188633362398974,
            "gain_rel": -0.044051472425428964,
            "points": 773,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.022677020741573937,
            "batteries": 4,
            "candidate_mae": 0.02255145955048516,
            "gain_abs": 0.00012556119108877647,
            "gain_rel": 0.005536935055079096,
            "points": 1600,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.01835756568154538,
            "batteries": 3,
            "candidate_mae": 0.017993099721474278,
            "gain_abs": 0.0003644659600711003,
            "gain_rel": 0.01985371951780585,
            "points": 1473,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.016005546270462096,
            "batteries": 3,
            "candidate_mae": 0.01574517626084584,
            "gain_abs": 0.00026037000961625506,
            "gain_rel": 0.016267486608486616,
            "points": 1118,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.016501867863832335,
            "batteries": 4,
            "candidate_mae": 0.016543958630415287,
            "gain_abs": -4.2090766582951467e-05,
            "gain_rel": -0.0025506668051319893,
            "points": 850,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.008373397854980888,
            "batteries": 3,
            "candidate_mae": 0.008356254887491131,
            "gain_abs": 1.7142967489756217e-05,
            "gain_rel": 0.0020473131441567393,
            "points": 1757,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.0301077653905105,
            "batteries": 2,
            "candidate_mae": 0.03117348104603139,
            "gain_abs": -0.0010657156555208894,
            "gain_rel": -0.03539670386354168,
            "points": 5252,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.017483392722833654,
            "batteries": 7,
            "candidate_mae": 0.01707526890340724,
            "gain_abs": 0.00040812381942641543,
            "gain_rel": 0.023343513807442973,
            "points": 7772,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.009058835385236866,
            "batteries": 3,
            "candidate_mae": 0.010736910877956479,
            "gain_abs": -0.0016780754927196127,
            "gain_rel": -0.1852418574085542,
            "points": 767,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.008401101327165744,
            "batteries": 4,
            "candidate_mae": 0.009036013907308061,
            "gain_abs": -0.0006349125801423175,
            "gain_rel": -0.07557492231277685,
            "points": 1513,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.012342276110265279,
            "batteries": 2,
            "candidate_mae": 0.01689378497274866,
            "gain_abs": -0.004551508862483383,
            "gain_rel": -0.3687738648706632,
            "points": 1209,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03227267468068397,
            "batteries": 4,
            "candidate_mae": 0.0323461485450893,
            "gain_abs": -7.347386440532955e-05,
            "gain_rel": -0.0022766586634762427,
            "points": 1342,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.056530216866287925,
            "batteries": 2,
            "candidate_mae": 0.055118979698920906,
            "gain_abs": 0.0014112371673670188,
            "gain_rel": 0.024964297779098334,
            "points": 2647,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.03475470705016851,
            "batteries": 3,
            "candidate_mae": 0.03380301150716842,
            "gain_abs": 0.0009516955430000917,
            "gain_rel": 0.02738321291634876,
            "points": 4456,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008519507464429097,
            "batteries": 3,
            "candidate_mae": 0.009754743446464556,
            "gain_abs": -0.0012352359820354594,
            "gain_rel": -0.1449891307910526,
            "points": 2664,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.016736633151637145,
            "batteries": 4,
            "candidate_mae": 0.015754824072507553,
            "gain_abs": 0.000981809079129592,
            "gain_rel": 0.05866228113110989,
            "points": 1445,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.015589226216372156,
            "batteries": 3,
            "candidate_mae": 0.016356058811693674,
            "gain_abs": -0.000766832595321518,
            "gain_rel": -0.04918990748342424,
            "points": 5192,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.014747334318627438,
            "batteries": 3,
            "candidate_mae": 0.014519866303251952,
            "gain_abs": 0.00022746801537548537,
            "gain_rel": 0.015424347916773629,
            "points": 767,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.015375497978476548,
            "batteries": 4,
            "candidate_mae": 0.015017085327023531,
            "gain_abs": 0.0003584126514530172,
            "gain_rel": 0.023310636959839776,
            "points": 1513,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.013550311549399651,
            "batteries": 2,
            "candidate_mae": 0.013286218811652293,
            "gain_abs": 0.0002640927377473585,
            "gain_rel": 0.019489790827655114,
            "points": 1209,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.03265786765234326,
            "batteries": 4,
            "candidate_mae": 0.03261693385899796,
            "gain_abs": 4.093379334530606e-05,
            "gain_rel": 0.0012534129227622422,
            "points": 1342,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.06541356589229588,
            "batteries": 2,
            "candidate_mae": 0.06520862292729451,
            "gain_abs": 0.0002049429650013701,
            "gain_rel": 0.003133034596199981,
            "points": 2647,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.03562331962620524,
            "batteries": 3,
            "candidate_mae": 0.03566790163164573,
            "gain_abs": -4.458200544048968e-05,
            "gain_rel": -0.0012514837445888746,
            "points": 4456,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.010248238959199943,
            "batteries": 3,
            "candidate_mae": 0.01019248372374959,
            "gain_abs": 5.5755235450353005e-05,
            "gain_rel": 0.005440469886809284,
            "points": 2664,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.013976750006160145,
            "batteries": 4,
            "candidate_mae": 0.014079866187258728,
            "gain_abs": -0.00010311618109858263,
            "gain_rel": -0.007377693745193622,
            "points": 1445,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.012650574705700912,
            "batteries": 3,
            "candidate_mae": 0.012671935994714502,
            "gain_abs": -2.1361289013590093e-05,
            "gain_rel": -0.0016885627341470695,
            "points": 5192,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.4444444444444444,
        "improved_groups": 8,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 43483,
        "population": "all",
        "positive_split_seed_count": 3,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 18,
        "window": "full"
      },
      "individual_cell_errors_reconstructed": false,
      "issues": [],
      "near": {
        "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
        "baseline": "QSR_PROJECTED_A",
        "baseline_mae": 0.011907816803178142,
        "baseline_model_seed_count": 2,
        "batteries": 57,
        "battery_level_improvement_not_estimated_from_group_means": true,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.011937048188208187,
            "candidate_mae": 0.011925156435556214,
            "gain_abs": 1.1891752651973717e-05,
            "gain_rel": 0.00099620546591416
          },
          "42": {
            "baseline_mae": 0.011878585418148097,
            "candidate_mae": 0.011781767654234252,
            "gain_abs": 9.681776391384442e-05,
            "gain_rel": 0.008150613941448474
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.009861516538972617,
            "candidate_mae": 0.009844964768242884,
            "gain_abs": 1.6551770729733573e-05,
            "gain_rel": 0.0016784204198533902
          },
          "G2": {
            "baseline_mae": 0.013954117067383667,
            "candidate_mae": 0.013861959321547582,
            "gain_abs": 9.215774583608456e-05,
            "gain_rel": 0.0066043408831286034
          }
        },
        "by_split_seed": {
          "G1/3407": {
            "baseline_mae": 0.009883145956160695,
            "candidate_mae": 0.009855464197214116,
            "gain_abs": 2.768175894657908e-05,
            "gain_rel": 0.0028009056093443157
          },
          "G1/42": {
            "baseline_mae": 0.009839887121784538,
            "candidate_mae": 0.00983446533927165,
            "gain_abs": 5.421782512888065e-06,
            "gain_rel": 0.0005510004785405287
          },
          "G2/3407": {
            "baseline_mae": 0.013990950420255681,
            "candidate_mae": 0.013994848673898311,
            "gain_abs": -3.898253642629912e-06,
            "gain_rel": -0.0002786267927149636
          },
          "G2/42": {
            "baseline_mae": 0.013917283714511654,
            "candidate_mae": 0.013729069969196853,
            "gain_abs": 0.00018821374531480077,
            "gain_rel": 0.013523741354683236
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.011853462044895232,
        "candidate_model_seed_count": 2,
        "deterministic_baseline_reused_across_paired_seeds": false,
        "deterministic_candidate_reused_across_paired_seeds": false,
        "gain_abs": 5.4354758282909935e-05,
        "gain_rel": 0.004564628359784885,
        "group_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.013948584246410212,
            "batteries": 1,
            "candidate_mae": 0.013961302200559914,
            "gain_abs": -1.2717954149702587e-05,
            "gain_rel": -0.0009117738348947968,
            "points": 90,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.006847755912113764,
            "batteries": 2,
            "candidate_mae": 0.006963507220328351,
            "gain_abs": -0.00011575130821458654,
            "gain_rel": -0.016903538867356686,
            "points": 186,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.009440433636563066,
            "batteries": 4,
            "candidate_mae": 0.009325521496181256,
            "gain_abs": 0.00011491214038181034,
            "gain_rel": 0.012172337077478347,
            "points": 338,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.00813482863657834,
            "batteries": 3,
            "candidate_mae": 0.007998892416805948,
            "gain_abs": 0.0001359362197723927,
            "gain_rel": 0.016710397458300975,
            "points": 285,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.007888879571004934,
            "batteries": 3,
            "candidate_mae": 0.007802256897916271,
            "gain_abs": 8.662267308866267e-05,
            "gain_rel": 0.010980351811559996,
            "points": 276,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.007786889921230984,
            "batteries": 4,
            "candidate_mae": 0.00779595192063975,
            "gain_abs": -9.061999408766126e-06,
            "gain_rel": -0.0011637508042920386,
            "points": 377,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.003906321185272493,
            "batteries": 3,
            "candidate_mae": 0.003921843592223006,
            "gain_abs": -1.552240695051367e-05,
            "gain_rel": -0.003973663765548986,
            "points": 272,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.02225289557587948,
            "batteries": 2,
            "candidate_mae": 0.022254350841179153,
            "gain_abs": -1.4552652996720206e-06,
            "gain_rel": -6.539667139989738e-05,
            "points": 184,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.008547060165700272,
            "batteries": 7,
            "candidate_mae": 0.008581056328352293,
            "gain_abs": -3.399616265202174e-05,
            "gain_rel": -0.003977527008461908,
            "points": 653,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.005147407684496523,
            "batteries": 3,
            "candidate_mae": 0.004959741799580881,
            "gain_abs": 0.00018766588491564255,
            "gain_rel": 0.03645832939964585,
            "points": 277,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.0033941815557989165,
            "batteries": 4,
            "candidate_mae": 0.003304672998702812,
            "gain_abs": 8.950855709610435e-05,
            "gain_rel": 0.026371175384881845,
            "points": 353,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0032298567292547192,
            "batteries": 2,
            "candidate_mae": 0.003624364431724483,
            "gain_abs": -0.0003945077024697639,
            "gain_rel": -0.12214402542889123,
            "points": 187,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.01520807524628409,
            "batteries": 4,
            "candidate_mae": 0.014517894023615866,
            "gain_abs": 0.0006901812226682239,
            "gain_rel": 0.04538254917149107,
            "points": 340,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.039258235477211106,
            "batteries": 2,
            "candidate_mae": 0.03917612585345112,
            "gain_abs": 8.210962375998498e-05,
            "gain_rel": 0.0020915260903065433,
            "points": 181,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029423937642042895,
            "batteries": 3,
            "candidate_mae": 0.029263120579481054,
            "gain_abs": 0.00016081706256184172,
            "gain_rel": 0.005465518059420284,
            "points": 275,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008416391406737236,
            "batteries": 3,
            "candidate_mae": 0.008553566039309256,
            "gain_abs": -0.0001371746325720194,
            "gain_rel": -0.016298509176060003,
            "points": 279,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.006643232565724494,
            "batteries": 4,
            "candidate_mae": 0.006452181758191513,
            "gain_abs": 0.00019105080753298136,
            "gain_rel": 0.02875871131152336,
            "points": 370,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.01486573529890303,
            "batteries": 3,
            "candidate_mae": 0.014905966409871262,
            "gain_abs": -4.023111096823108e-05,
            "gain_rel": -0.002706298084777536,
            "points": 279,
            "seed_count": 2,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "group_seed_pairs": [
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.014756816883533324,
            "batteries": 1,
            "candidate_mae": 0.01478408756204623,
            "gain_abs": -2.7270678512906696e-05,
            "gain_rel": -0.0018480054830345698,
            "points": 90,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.006300623650573364,
            "batteries": 2,
            "candidate_mae": 0.006365741281117309,
            "gain_abs": -6.511763054394513e-05,
            "gain_rel": -0.010335108737691284,
            "points": 186,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.0080126244401003,
            "batteries": 4,
            "candidate_mae": 0.007918892045392216,
            "gain_abs": 9.373239470808307e-05,
            "gain_rel": 0.011698089110352684,
            "points": 338,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.008528131873885918,
            "batteries": 3,
            "candidate_mae": 0.008428783188967705,
            "gain_abs": 9.934868491821326e-05,
            "gain_rel": 0.011649524935517228,
            "points": 285,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.00837508642269755,
            "batteries": 3,
            "candidate_mae": 0.008329173923328015,
            "gain_abs": 4.5912499369533954e-05,
            "gain_rel": 0.00548203290715965,
            "points": 276,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.0077168758217200225,
            "batteries": 4,
            "candidate_mae": 0.007716690459463046,
            "gain_abs": 1.8536225697678849e-07,
            "gain_rel": 2.402037576593696e-05,
            "points": 377,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.003969291280078371,
            "batteries": 3,
            "candidate_mae": 0.003993061993871481,
            "gain_abs": -2.3770713793109903e-05,
            "gain_rel": -0.005988654426147473,
            "points": 272,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.022218880968733742,
            "batteries": 2,
            "candidate_mae": 0.022237008578215436,
            "gain_abs": -1.8127609481694007e-05,
            "gain_rel": -0.0008158650972208302,
            "points": 184,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.00868065275473825,
            "batteries": 7,
            "candidate_mae": 0.008736749021043407,
            "gain_abs": -5.6096266305157017e-05,
            "gain_rel": -0.006462217518669597,
            "points": 653,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "8d9e643eddd50c40",
            "baseline_mae": 0.0131403516092871,
            "batteries": 1,
            "candidate_mae": 0.013138516839073596,
            "gain_abs": 1.8347702135032562e-06,
            "gain_rel": 0.00013962870005750154,
            "points": 90,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "6089653842cb33ad",
            "baseline_mae": 0.0073948881736541645,
            "batteries": 2,
            "candidate_mae": 0.007561273159539392,
            "gain_abs": -0.00016638498588522795,
            "gain_rel": -0.02250000026748332,
            "points": 186,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "0c041db98381a7c7",
            "baseline_mae": 0.010868242833025833,
            "batteries": 4,
            "candidate_mae": 0.010732150946970297,
            "gain_abs": 0.00013609188605553588,
            "gain_rel": 0.012521976932829212,
            "points": 338,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ff8ec28695c942af",
            "baseline_mae": 0.007741525399270762,
            "batteries": 3,
            "candidate_mae": 0.00756900164464419,
            "gain_abs": 0.00017252375462657212,
            "gain_rel": 0.022285498752329037,
            "points": 285,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "144c14e2f43a12d4",
            "baseline_mae": 0.007402672719312318,
            "batteries": 3,
            "candidate_mae": 0.007275339872504528,
            "gain_abs": 0.00012733284680778965,
            "gain_rel": 0.017200928858518875,
            "points": 276,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9b4aa30e6788cf4f",
            "baseline_mae": 0.007856904020741944,
            "batteries": 4,
            "candidate_mae": 0.007875213381816454,
            "gain_abs": -1.830936107450991e-05,
            "gain_rel": -0.0023303531551580434,
            "points": 377,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "949c815b110b4ccf",
            "baseline_mae": 0.003843351090466615,
            "batteries": 3,
            "candidate_mae": 0.0038506251905745313,
            "gain_abs": -7.2741001079161365e-06,
            "gain_rel": -0.0018926452298254645,
            "points": 272,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "ebdfed34c8ade219",
            "baseline_mae": 0.02228691018302522,
            "batteries": 2,
            "candidate_mae": 0.022271693104142874,
            "gain_abs": 1.5217078882346496e-05,
            "gain_rel": 0.0006827810027222416,
            "points": 184,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "a2eaae383edb7029",
            "baseline_mae": 0.008413467576662293,
            "batteries": 7,
            "candidate_mae": 0.008425363635661178,
            "gain_abs": -1.1896058998884726e-05,
            "gain_rel": -0.0014139305691130994,
            "points": 653,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.005060505412906935,
            "batteries": 3,
            "candidate_mae": 0.004720720588633222,
            "gain_abs": 0.00033978482427371275,
            "gain_rel": 0.06714444438831817,
            "points": 277,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.003618196736004247,
            "batteries": 4,
            "candidate_mae": 0.003446255862679196,
            "gain_abs": 0.00017194087332505093,
            "gain_rel": 0.047521150968405805,
            "points": 353,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0028882570874024047,
            "batteries": 2,
            "candidate_mae": 0.0037082277830762607,
            "gain_abs": -0.0008199706956738559,
            "gain_rel": -0.28389809870121646,
            "points": 187,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.016542263915045916,
            "batteries": 4,
            "candidate_mae": 0.015071383366940335,
            "gain_abs": 0.0014708805481055808,
            "gain_rel": 0.08891652047503307,
            "points": 340,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.037680609722083785,
            "batteries": 2,
            "candidate_mae": 0.03754877967915562,
            "gain_abs": 0.0001318300429281674,
            "gain_rel": 0.00349861756220215,
            "points": 181,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.029305353100628716,
            "batteries": 3,
            "candidate_mae": 0.02898208907038285,
            "gain_abs": 0.00032326403024586503,
            "gain_rel": 0.011030886716697835,
            "points": 275,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008056262609105401,
            "batteries": 3,
            "candidate_mae": 0.008326786969785886,
            "gain_abs": -0.0002705243606804849,
            "gain_rel": -0.03357938709380341,
            "points": 279,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.007325145088066628,
            "batteries": 4,
            "candidate_mae": 0.006900871361229333,
            "gain_abs": 0.00042427372683729453,
            "gain_rel": 0.05792018065669138,
            "points": 370,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.014778959759360851,
            "batteries": 3,
            "candidate_mae": 0.014856515040888979,
            "gain_abs": -7.755528152812718e-05,
            "gain_rel": -0.005247682028432645,
            "points": 279,
            "seed": 42,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "9e522151be815507",
            "baseline_mae": 0.0052343099560861125,
            "batteries": 3,
            "candidate_mae": 0.0051987630105285385,
            "gain_abs": 3.5546945557574094e-05,
            "gain_rel": 0.006791142644550966,
            "points": 277,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "8fb778116a603029",
            "baseline_mae": 0.003170166375593586,
            "batteries": 4,
            "candidate_mae": 0.0031630901347264283,
            "gain_abs": 7.076240867157774e-06,
            "gain_rel": 0.002232135487158086,
            "points": 353,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "10cfdd309e6b69e9",
            "baseline_mae": 0.0035714563711070338,
            "batteries": 2,
            "candidate_mae": 0.0035405010803727056,
            "gain_abs": 3.095529073432815e-05,
            "gain_rel": 0.008667413939242112,
            "points": 187,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "32f27bffd03d82cb",
            "baseline_mae": 0.013873886577522265,
            "batteries": 4,
            "candidate_mae": 0.0139644046802914,
            "gain_abs": -9.051810276913472e-05,
            "gain_rel": -0.006524350783996415,
            "points": 340,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "02f1133aec375dd3",
            "baseline_mae": 0.04083586123233843,
            "batteries": 2,
            "candidate_mae": 0.04080347202774662,
            "gain_abs": 3.2389204591809495e-05,
            "gain_rel": 0.0007931559079292805,
            "points": 181,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "87c00b8b13bf7d2d",
            "baseline_mae": 0.02954252218345707,
            "batteries": 3,
            "candidate_mae": 0.029544152088579256,
            "gain_abs": -1.6299051221850547e-06,
            "gain_rel": -5.517149524551268e-05,
            "points": 275,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "40291a79d34869e3",
            "baseline_mae": 0.008776520204369071,
            "batteries": 3,
            "candidate_mae": 0.008780345108832625,
            "gain_abs": -3.824904463553894e-06,
            "gain_rel": -0.00043581104748665695,
            "points": 279,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "a2896d11bf89dd37",
            "baseline_mae": 0.00596132004338236,
            "batteries": 4,
            "candidate_mae": 0.006003492155153692,
            "gain_abs": -4.2172111771331816e-05,
            "gain_rel": -0.007074290839014242,
            "points": 370,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          },
          {
            "anonymous_split_group_id": "f345d048509f6f33",
            "baseline_mae": 0.01495251083844521,
            "batteries": 3,
            "candidate_mae": 0.014955417778853545,
            "gain_abs": -2.9069404083349737e-06,
            "gain_rel": -0.0001944115232380091,
            "points": 279,
            "seed": 3407,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "improved_group_fraction": 0.5,
        "improved_groups": 9,
        "issues": [],
        "paired_training_seed_count": 2,
        "points": 5202,
        "population": "all",
        "positive_split_seed_count": 3,
        "split_seed_count": 4,
        "status": "COMPLETE",
        "tested_groups": 18,
        "window": "near"
      },
      "no_stage_route": true,
      "population": "all",
      "scope": "fixed_development_test_benchmark_not_stage_authorization",
      "source_validation_only": false,
      "status": "COMPLETE",
      "test_results_used": true
    },
    "paired": {
      "baseline": "QSR_PROJECTED_A",
      "baseline_mae": 0.02102779086139053,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.020953102484941463,
          "candidate_mae": 0.020897378553136697,
          "gain_abs": 5.572393180476587e-05,
          "gain_rel": 0.0026594597074496933
        },
        "42": {
          "baseline_mae": 0.021102479237839596,
          "candidate_mae": 0.021307358510001456,
          "gain_abs": -0.00020487927216186058,
          "gain_rel": -0.009708777336194904
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.02102779086139053,
          "candidate_mae": 0.021102368531569077,
          "gain_abs": -7.457767017854736e-05,
          "gain_rel": -0.0035466241161586135
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.019363990670522406,
          "candidate_mae": 0.019256882029502244,
          "gain_abs": 0.00010710864102016215,
          "gain_rel": 0.005531330955618177
        },
        "G2": {
          "baseline_mae": 0.022691591052258653,
          "candidate_mae": 0.02294785503363591,
          "gain_abs": -0.00025626398137725687,
          "gain_rel": -0.01129334566214779
        }
      },
      "candidate": "QSR_FULL_A",
      "candidate_mae": 0.021102368531569077,
      "candidate_minus_baseline": 7.457767017854736e-05,
      "contrast": "QSR_FULL_A - QSR_PROJECTED_A",
      "deterministic_baseline_reused_across_seeds": false,
      "frozen_intervention_comparison": false,
      "gain_abs": -7.457767017854736e-05,
      "gain_rel": -0.0035466241161586135,
      "improved_batteries": 31,
      "improved_battery_fraction": 0.543859649122807,
      "improved_battery_fraction_by_seed": {
        "3407": 0.6666666666666666,
        "42": 0.5087719298245614
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.6551724137931034,
        "G2": 0.42857142857142855
      },
      "improved_group_fraction": 0.4444444444444444,
      "improved_groups": 8,
      "information_budget_match": true,
      "missing": [],
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "full"
    },
    "pass": false
  },
  "phase": "P1",
  "physical_state_identification": false,
  "reference_resources": {
    "HierGRU_Flow_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "HierGRU_Flow_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.00026037620768497825,
          0.0046617269294234156
        ],
        "gain_abs_ci95": [
          -0.0046617269294234156,
          0.00026037620768497825
        ],
        "gain_rel_ci95": [
          -0.22018548036761967,
          0.016893873568559033
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "HierGRU_Flow_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierGRU_Flow_A",
          "baseline_mae": 0.019073671421851773,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.019330985735741227,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": -0.0015663928173954705,
              "gain_rel": -0.08103015742747942
            },
            "42": {
              "baseline_mae": 0.01881635710796232,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": -0.0024910014020391377,
              "gain_rel": -0.13238489191858752
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.01724063527189111,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": -0.002016246757611133,
              "gain_rel": -0.11694735871469848
            },
            "G2": {
              "baseline_mae": 0.020906707571812434,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": -0.0020411474618234754,
              "gain_rel": -0.09763122456332923
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018587836257507664,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": 0.0004887363474107981,
              "gain_rel": 0.026293342626869574
            },
            "G1/42": {
              "baseline_mae": 0.015893434286274554,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": -0.004521229862633064,
              "gain_rel": -0.2844715485146947
            },
            "G2/3407": {
              "baseline_mae": 0.020074135213974793,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": -0.003621521982201739,
              "gain_rel": -0.18040737215322647
            },
            "G2/42": {
              "baseline_mae": 0.02173927992965008,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": -0.00046077294144521164,
              "gain_rel": -0.021195409550652414
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.002028697109717304,
          "gain_rel": -0.10636112287187274,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.025497214198391807,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": -0.014306281380653665,
              "gain_rel": -0.5610919400581421,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.014821573909295263,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": 0.006323336397989791,
              "gain_rel": 0.42663056141589306,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.012578821090896204,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": -0.007321662651358994,
              "gain_rel": -0.5820627067077037,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.017767320317290572,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": -0.0007567125952632169,
              "gain_rel": -0.04259013637114478,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.013792185998166675,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.002751670607373727,
              "gain_rel": -0.19950938942815105,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016286395736126266,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": -2.9478301857080447e-05,
              "gain_rel": -0.001809995430216157,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.010857524301796834,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.002047603938358634,
              "gain_rel": 0.18858847389545072,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.028771570097669206,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": -0.0018512634534878294,
              "gain_rel": -0.06434349766813043,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.014793111797387157,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.0004999078351459116,
              "gain_rel": 0.03379328446866792,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013703348051192783,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": 0.0010749594605885676,
              "gain_rel": 0.07844502354991996,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.009398355224823747,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": -0.002628194392342048,
              "gain_rel": -0.27964407914698036,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.011913628608259307,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": -0.0031763732839411706,
              "gain_rel": -0.2666167788493172,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03121557669673701,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": -0.0012659645053066174,
              "gain_rel": -0.040555537948429116,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04565351699517476,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": -0.014510284317932949,
              "gain_rel": -0.31783497248342507,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.033271549175726264,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": -0.0014639073936808106,
              "gain_rel": -0.043998774627206874,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008816241238031687,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": -0.001157372347075386,
              "gain_rel": -0.13127730013587752,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.014053831708415107,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": -0.0008635134214680339,
              "gain_rel": -0.06144327322142204,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.020134320447951274,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": 0.005620323044747185,
              "gain_rel": 0.2791414321271056,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.019007095906758902,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": -0.03690869640619558,
              "gain_rel": -1.941837752976818,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.011941471492108276,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": 0.004706997815082329,
              "gain_rel": 0.3941723445216134,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.01388416271551103,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": -0.0033653452185142107,
              "gain_rel": -0.24238733638251975,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.015473441774847151,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": -0.0035815243287861485,
              "gain_rel": -0.2314626817291609,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.012466110938229228,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.004876426012005735,
              "gain_rel": -0.39117460418641326,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.017088585938793022,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": 0.001000796493241616,
              "gain_rel": 0.05856520234185643,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.012778880382798986,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.003515294543413717,
              "gain_rel": 0.27508627032345334,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02662556798689035,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": -0.0034466180693923307,
              "gain_rel": -0.12944768243401772,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.013775591440534028,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.002264452419458777,
              "gain_rel": 0.1643815025462887,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.03198733249002471,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": 0.008296133644888248,
              "gain_rel": 0.25935684532229775,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.01770167632648225,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": 0.007939674980897253,
              "gain_rel": 0.448526729020531,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.01127347946628138,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": -0.011277980084203781,
              "gain_rel": -1.0003992217252768,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.02006119885973399,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": 0.002068099138259713,
              "gain_rel": 0.10308950889324546,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.015118261058104121,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": -0.0006269152027417197,
              "gain_rel": -0.04146741482583824,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.015484205533459514,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": -0.0010597530969557734,
              "gain_rel": -0.06844090868374059,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.00893616822079468,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": 0.0005799133333035493,
              "gain_rel": 0.06489507795456187,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03091757220844806,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": -0.0002559088375833282,
              "gain_rel": -0.008277132365309152,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015810632154240285,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": -0.0012646367491669537,
              "gain_rel": -0.07998647598842455,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013123028308416176,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.0023861174304596975,
              "gain_rel": 0.18182673803495583,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.007248011263878909,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": -0.0017880026434291523,
              "gain_rel": -0.24668872306253417,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.013408225383364477,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": -0.0034855595893841847,
              "gain_rel": -0.2599568167841736,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03099590258212782,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": -0.0013502459629614778,
              "gain_rel": -0.04356207919365533,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.05304722808592631,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": -0.002071751612994596,
              "gain_rel": -0.039054851454985676,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.032309895182544304,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": -0.001493116324624115,
              "gain_rel": -0.0462123543325756,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008676463794328881,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": -0.001078279652135675,
              "gain_rel": -0.12427639620192517,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.013603429263439418,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": -0.0021513948090681346,
              "gain_rel": -0.1581509167581901,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.023241335502824433,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": 0.0068852766911307595,
              "gain_rel": 0.2962513359137222,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.01428366779396939,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": -0.00023619850928256227,
              "gain_rel": -0.016536264542800837,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011548699185768587,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": -0.003468386141254944,
              "gain_rel": -0.30032699661352524,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.010419031833154138,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": -0.0028671869784981548,
              "gain_rel": -0.27518746697505536,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.031435250811346196,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": -0.0011816830476517604,
              "gain_rel": -0.037591017000101215,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.03825980590442321,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.026948817022871302,
              "gain_rel": -0.7043636627481101,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03423320316890823,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": -0.0014346984627374992,
              "gain_rel": -0.041909559431486144,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008956018681734491,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": -0.0012364650420150988,
              "gain_rel": -0.13805967650970058,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.014504234153390798,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": 0.0004243679661320703,
              "gain_rel": 0.02925821257738463,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.017027305393078115,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": 0.0043553693983636125,
              "gain_rel": 0.2557873543593188,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.2777777777777778,
          "improved_groups": 5,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierGRU_Flow_A",
          "baseline_mae": 0.011525360554255366,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.011468021146663314,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": -0.00045713528889290006,
              "gain_rel": -0.03986174101413357
            },
            "42": {
              "baseline_mae": 0.011582699961847416,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": -0.00019906769238683605,
              "gain_rel": -0.017186639819951374
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.009282296444062896,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": -0.0005626683241799872,
              "gain_rel": -0.06061736204728505
            },
            "G2": {
              "baseline_mae": 0.013768424664447835,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": -9.353465709974716e-05,
              "gain_rel": -0.0067934175026768216
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.009307097383014253,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": -0.0005483668141998636,
              "gain_rel": -0.05891920881806291
            },
            "G1/42": {
              "baseline_mae": 0.00925749550511154,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": -0.0005769698341601091,
              "gain_rel": -0.062324614021312175
            },
            "G2/3407": {
              "baseline_mae": 0.013628944910312375,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": -0.00036590376358593656,
              "gain_rel": -0.02684754880101354
            },
            "G2/42": {
              "baseline_mae": 0.013907904418583293,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.0001788344493864405,
              "gain_rel": 0.012858475583675113
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.0003281014906398663,
          "gain_rel": -0.02846778537602674,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.01405993059775804,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": 9.8628397198125e-05,
              "gain_rel": 0.007014856617702795,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009496025610164932,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": 0.0025325183898365815,
              "gain_rel": 0.2666924557496634,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0034852321296887346,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": -0.005840289366492521,
              "gain_rel": -1.6757246430567354,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.006988981905547698,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": -0.0010099105112582503,
              "gain_rel": -0.1445003757209052,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.006454087391068539,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.001348169506847732,
              "gain_rel": -0.20888615619202652,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007707754068715824,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": -8.81978519239263e-05,
              "gain_rel": -0.01144274339030913,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.004613926602817573,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.0006920830105945665,
              "gain_rel": 0.14999870396116277,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022186754191999128,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": -6.759664918002534e-05,
              "gain_rel": -0.0030467119523234134,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.0085479754988056,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": -3.308082954669306e-05,
              "gain_rel": -0.0038700192286834946,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005417829202538037,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.0004580874029571566,
              "gain_rel": 0.08455183539978722,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003174144280847949,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": -0.0001305287178548632,
              "gain_rel": -0.041122490443311996,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0033123973804005274,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": -0.00031196705132395574,
              "gain_rel": -0.09418165017575078,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.014375442028825375,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": -0.00014245199479049134,
              "gain_rel": -0.009909399273069252,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.03749414040558001,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": -0.0016819854478711121,
              "gain_rel": -0.044859954907001766,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02922832916347487,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": -3.4791416006183656e-05,
              "gain_rel": -0.0011903320169823696,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00830159351192225,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -0.0002519725273870052,
              "gain_rel": -0.03035230850861794,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.00590883094847963,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": -0.0005433508097118823,
              "gain_rel": -0.09195572092846709,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01670311505796187,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 0.0017971486480906074,
              "gain_rel": 0.10759362201926287,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013433677355448407,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": -0.0013504102065978237,
              "gain_rel": -0.10052424000269194,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.00871157463207061,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.0023458333509533014,
              "gain_rel": 0.2692777655049179,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.004984307589694086,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": -0.00293458445569813,
              "gain_rel": -0.588764718647358,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.006292085037201268,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": -0.0021366981517664365,
              "gain_rel": -0.3395850722190563,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.005903061816214843,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.002426112107113172,
              "gain_rel": -0.4109921567226348,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.008113071886295228,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": 0.0003963814268321819,
              "gain_rel": 0.04885713233994115,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.005034463816104112,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.001041401822232631,
              "gain_rel": 0.20685456490945905,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022204098836499424,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": -3.290974171601263e-05,
              "gain_rel": -0.0014821471458195418,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.00864111857647588,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": -9.563044456752622e-05,
              "gain_rel": -0.01106690571610317,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.014686183840067674,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": 0.0015476670009940772,
              "gain_rel": 0.10538251582903688,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.010280476588259254,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": 0.0027192034287198616,
              "gain_rel": 0.2645016897198432,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0019861566696833827,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": -0.008745994277286914,
              "gain_rel": -4.4034765287076425,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007685878773894127,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": 0.00011687712924993675,
              "gain_rel": 0.015206735974931308,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007005112965922235,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": -0.0002702269065822929,
              "gain_rel": -0.03857566721577017,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00730243625113642,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": -0.0005727771306800345,
              "gain_rel": -0.0784364438088587,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.004193389389531034,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": 0.0003427641989565025,
              "gain_rel": 0.08173917733760361,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022169409547498835,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": -0.00010228355664403804,
              "gain_rel": -0.004613724890818201,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.00845483242113532,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": 2.9468785474141834e-05,
              "gain_rel": 0.003485436967440775,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005247872454021314,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.0005271518653880919,
              "gain_rel": 0.10045058640557251,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003197125318296914,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": -0.00024913054438228206,
              "gain_rel": -0.07792329658037682,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0035805288913576755,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": -0.00012769889171858513,
              "gain_rel": -0.035664812543982544,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.0150476517924885,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": -2.3731574451834117e-05,
              "gain_rel": -0.0015770948702893606,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.038128747532756406,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.000579967853600788,
              "gain_rel": 0.015210776412273641,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029121459518717835,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.0001393704483349835,
              "gain_rel": 0.0047858332184691176,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008253241782945777,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": -7.354518684010887e-05,
              "gain_rel": -0.008911066557153359,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.005720821648507298,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": -0.0011800497127220349,
              "gain_rel": -0.2062727673095592,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01687369082815793,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.0020171757872689527,
              "gain_rel": 0.11954561736444734,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005587785951054761,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": 0.00038902294052622216,
              "gain_rel": 0.0696202295388193,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003151163243398984,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": -1.1926891327444355e-05,
              "gain_rel": -0.0037849169992791244,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0030442658694433793,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": -0.0004962352109293263,
              "gain_rel": -0.16300652840813118,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.013703232265162247,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -0.00026117241512915203,
              "gain_rel": -0.019059183269711566,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.036859533278403606,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": -0.003943938749343012,
              "gain_rel": -0.10699915051973292,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029335198808231905,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": -0.0002089532803473508,
              "gain_rel": -0.00712295429505374,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008349945240898724,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -0.00043039986793390154,
              "gain_rel": -0.05154523239574881,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.006096840248451961,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": 9.334809329826933e-05,
              "gain_rel": 0.015310897037522213,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.016532539287765807,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": 0.001577121508912262,
              "gain_rel": 0.0953949953761394,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.2777777777777778,
          "improved_groups": 5,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "HierGRU_Flow_A",
        "baseline_mae": 0.019073671421851773,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.019330985735741227,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": -0.0015663928173954705,
            "gain_rel": -0.08103015742747942
          },
          "42": {
            "baseline_mae": 0.01881635710796232,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": -0.0024910014020391377,
            "gain_rel": -0.13238489191858752
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.019073671421851773,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": -0.002028697109717304,
            "gain_rel": -0.10636112287187274
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01724063527189111,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": -0.002016246757611133,
            "gain_rel": -0.11694735871469848
          },
          "G2": {
            "baseline_mae": 0.020906707571812434,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.0020411474618234754,
            "gain_rel": -0.09763122456332923
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": 0.002028697109717304,
        "contrast": "QSR_FULL_A - HierGRU_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "frozen_intervention_comparison": false,
        "gain_abs": -0.002028697109717304,
        "gain_rel": -0.10636112287187274,
        "improved_batteries": 19,
        "improved_battery_fraction": 0.3333333333333333,
        "improved_battery_fraction_by_seed": {
          "3407": 0.38596491228070173,
          "42": 0.3684210526315789
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.41379310344827586,
          "G2": 0.25
        },
        "improved_group_fraction": 0.2777777777777778,
        "improved_groups": 5,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "HierMamba_Flow_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "HierMamba_Flow_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.0002802779873542266,
          0.0036304563204952265
        ],
        "gain_abs_ci95": [
          -0.0036304563204952265,
          0.0002802779873542266
        ],
        "gain_rel_ci95": [
          -0.19437897932302095,
          0.013625061884595372
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": false,
        "protocol_group_improvement_at_least_0_60": false
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "HierMamba_Flow_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierMamba_Flow_A",
          "baseline_mae": 0.01959056322860304,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.018334451718719804,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": -0.0025629268344168933,
              "gain_rel": -0.13978748171673436
            },
            "42": {
              "baseline_mae": 0.020846674738486278,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": -0.00046068377151517806,
              "gain_rel": -0.022098669322291604
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.01747861666287765,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": -0.0017782653666245929,
              "gain_rel": -0.10173947978396948
            },
            "G2": {
              "baseline_mae": 0.02170250979432843,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": -0.0012453452393074785,
              "gain_rel": -0.05738254474295538
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.015769713602009145,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": -0.0023293863080877213,
              "gain_rel": -0.14771265774864453
            },
            "G1/42": {
              "baseline_mae": 0.01918751972374616,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": -0.0012271444251614576,
              "gain_rel": -0.063955344037654
            },
            "G2/3407": {
              "baseline_mae": 0.020899189835430463,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": -0.002796467360746069,
              "gain_rel": -0.1338074529571098
            },
            "G2/42": {
              "baseline_mae": 0.022505829753226396,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": 0.00030577688213110493,
              "gain_rel": 0.013586563369753977
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.0015118053029660357,
          "gain_rel": -0.07717007853856579,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.023568658835173804,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": -0.016234836743871668,
              "gain_rel": -0.68883159018123,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009654501719145456,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": 0.0011562642078399837,
              "gain_rel": 0.11976425521236818,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.01161062138049838,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": -0.008289862361756817,
              "gain_rel": -0.7139895523318648,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.019945152972839414,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": 0.0014211200602856251,
              "gain_rel": 0.07125139938614936,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01617911644319387,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.00036474016234653087,
              "gain_rel": -0.022543886350479138,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016395587278455928,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": 7.971324047258144e-05,
              "gain_rel": 0.004861871619403713,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.011406337118962624,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.0025964167555244232,
              "gain_rel": 0.2276293194252495,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03464454550049717,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": 0.004021711949340135,
              "gain_rel": 0.11608499667811838,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.013903028717132232,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": -0.00039017524510901423,
              "gain_rel": -0.028064046550390454,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012316341074660116,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": -0.00031204751594409927,
              "gain_rel": -0.02533605671136471,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.007529605690659219,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": -0.004496943926506576,
              "gain_rel": -0.5972349829799477,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.014316755693461794,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": -0.0007732461987386835,
              "gain_rel": -0.05400987593102614,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.031061050196421122,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": -0.0014204910056225054,
              "gain_rel": -0.0457322272312021,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.05746776365676121,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": -0.0026960376563464963,
              "gain_rel": -0.04691391285815768,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03433621551861889,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": -0.0003992410507881877,
              "gain_rel": -0.011627404032680842,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008503409296698534,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": -0.0014702042884085394,
              "gain_rel": -0.17289586295456214,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015612515027187197,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": 0.0006951698973040564,
              "gain_rel": 0.044526451766003554,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014178931994487791,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": -0.00033506540871629763,
              "gain_rel": -0.023631216289531385,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.034595055852540676,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": -0.021320736460413804,
              "gain_rel": -0.6162943211102808,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.006436443533274632,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": -0.0007980301437513155,
              "gain_rel": -0.1239861951131429,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.011334417733413642,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": -0.005915090200611598,
              "gain_rel": -0.5218697898502566,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.022215852686940384,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": 0.003160886583307085,
              "gain_rel": 0.14228067802975736,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.016760029804546283,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.0005825071456886793,
              "gain_rel": -0.03475573447552402,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016501893448254045,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": 0.00041410400270263867,
              "gain_rel": 0.025094332598932897,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.014683612205679404,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.005420026366294135,
              "gain_rel": 0.3691207783461994,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03787545016862483,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": 0.007803264112342147,
              "gain_rel": 0.20602432651232738,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.012284922080441558,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.0007737830593663071,
              "gain_rel": 0.06298640351966278,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.012542261817806936,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": -0.011148937027329525,
              "gain_rel": -0.8889096073166619,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.01287255990501628,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": 0.003110558559431282,
              "gain_rel": 0.2416425778853152,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.011886825027583122,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": -0.010664634522902039,
              "gain_rel": -0.8971810805791272,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.017674453258738444,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": -0.0003186464627358346,
              "gain_rel": -0.018028646095646115,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.015598203081841457,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": -0.00014697317900438413,
              "gain_rel": -0.009422442972003741,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016289281108657808,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": -0.00025467752175747926,
              "gain_rel": -0.01563466920723207,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.00812906203224584,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": -0.00022719285524529058,
              "gain_rel": -0.027948225065090728,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03141364083236952,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": 0.00024015978633813023,
              "gain_rel": 0.007645079652488503,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015521135353822905,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": -0.0015541335495843338,
              "gain_rel": -0.10013014603352105,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013867106324421175,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.0031301954464646956,
              "gain_rel": 0.22572809158837634,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008501367794537576,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": -0.0005346461127704854,
              "gain_rel": -0.06288942270136978,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.01377964589389587,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": -0.0031141390788527908,
              "gain_rel": -0.22599558093378125,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03089974277853694,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": -0.0014464057665523576,
              "gain_rel": -0.046809637766856614,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06164657535579175,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": 0.0065275956568708465,
              "gain_rel": 0.10588740119296138,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03394838604984677,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.00014537454267835037,
              "gain_rel": 0.004282222502857585,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008638195758963985,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": -0.001116547687500571,
              "gain_rel": -0.12925704842263072,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.016957740696182177,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": 0.0012029166236746242,
              "gain_rel": 0.070936137379754,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01431370712686133,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": -0.002042351684832343,
              "gain_rel": -0.14268502678803827,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.010765575824899058,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": -0.003754290478352894,
              "gain_rel": -0.34873104229778584,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0065578435867808624,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": -0.008459241740242669,
              "gain_rel": -1.2899425898621,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.014853865493027717,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": 0.0015676466813754238,
              "gain_rel": 0.1055379612876705,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.0312223576143053,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": -0.0013945762446926566,
              "gain_rel": -0.04466594937896992,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.053288951957730674,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.01191967096956384,
              "gain_rel": -0.22367996614042326,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.034724044987391,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": -0.0009438566442547328,
              "gain_rel": -0.02718164443680067,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008368622834433084,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": -0.001823860889316506,
              "gain_rel": -0.21794038581977268,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.014267289358192216,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": 0.00018742317093348865,
              "gain_rel": 0.013136564783125469,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014044156862114252,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": 0.0013722208673997496,
              "gain_rel": 0.09770760045421276,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.3333333333333333,
          "improved_groups": 6,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "HierMamba_Flow_A",
          "baseline_mae": 0.011575042393237938,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.011391299686610463,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": -0.0005338567489457501,
              "gain_rel": -0.04686530629803857
            },
            "42": {
              "baseline_mae": 0.011758785099865412,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": -2.298255436884028e-05,
              "gain_rel": -0.0019545007561285674
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.009177646872553919,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": -0.0006673178956889646,
              "gain_rel": -0.07271121943954965
            },
            "G2": {
              "baseline_mae": 0.013972437913921956,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 0.00011047859237437417,
              "gain_rel": 0.00790689449149706
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.008986243617626826,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": -0.00086922057958729,
              "gain_rel": -0.09672791174749414
            },
            "G1/42": {
              "baseline_mae": 0.00936905012748101,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": -0.0004654152117906391,
              "gain_rel": -0.04967581616683825
            },
            "G2/3407": {
              "baseline_mae": 0.013796355755594101,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": -0.00019849291830421022,
              "gain_rel": -0.014387344152366175
            },
            "G2/42": {
              "baseline_mae": 0.014148520072249812,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.00041945010305295856,
              "gain_rel": 0.029646217477942917
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -0.00027841965165729433,
          "gain_rel": -0.024053445525171056,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013024706987270013,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": -0.0009365952132899015,
              "gain_rel": -0.07190911966045023,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008415712409362716,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": 0.0014522051890343652,
              "gain_rel": 0.17255879459696677,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0035413696921069836,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": -0.005784151804074272,
              "gain_rel": -1.6333092297497231,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007283533307506676,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": -0.0007153591092992715,
              "gain_rel": -0.0982159453519621,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007112175500291888,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.0006900813976243834,
              "gain_rel": -0.09702817339027447,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007679781332045233,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": -0.00011617058859451652,
              "gain_rel": -0.015126809419660736,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.004781359874561472,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.0008595162823384654,
              "gain_rel": 0.1797639803084885,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022185394015176954,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": -6.895682600219916e-05,
              "gain_rel": -0.0031082083083593657,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008574788734663337,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": -6.267593688956408e-06,
              "gain_rel": -0.0007309327241637849,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.0051869029280395855,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.00022716112845870464,
              "gain_rel": 0.0437951377942138,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0032158335930668937,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": -8.883940563591836e-05,
              "gain_rel": -0.027625622739761702,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0038462599399333944,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": 0.00022189550820891132,
              "gain_rel": 0.057691240757054466,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.013870273723491516,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": -0.0006476203001243505,
              "gain_rel": -0.04669124150214155,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.040320049825297,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": 0.0011439239718458796,
              "gain_rel": 0.02837109519463381,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029711256645429007,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": 0.0004481360659479537,
              "gain_rel": 0.01508303978172186,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008267517484431507,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -0.00028604855487774847,
              "gain_rel": -0.03459908677742794,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.006372614301794999,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": -7.956745639651347e-05,
              "gain_rel": -0.012485842172199469,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.0149612327838137,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 5.5266373942437774e-05,
              "gain_rel": 0.003693971930055758,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013960860829818799,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": -0.0008232267322274313,
              "gain_rel": -0.05896676016346451,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.007617625042948073,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.001251883761830764,
              "gain_rel": 0.16434042825324943,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.003382455319996974,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": -0.004536436725395242,
              "gain_rel": -1.3411667845472974,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007812316921914586,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": -0.0006164662670531187,
              "gain_rel": -0.07890953134835699,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007277261031925088,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.0010519128914029275,
              "gain_rel": -0.14454791257153243,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007700725836758844,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": -1.5964622704201827e-05,
              "gain_rel": -0.0020731322011226373,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.005611897982216869,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.001618835988345388,
              "gain_rel": 0.28846497093767537,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02217794733729321,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": -5.9061240922225755e-05,
              "gain_rel": -0.002663061645155575,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008780360844456662,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": 4.361182341325494e-05,
              "gain_rel": 0.004966973930324123,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.012088553144721225,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": -0.0010499636943523717,
              "gain_rel": -0.08685602667105494,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.00921379977577736,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": 0.0016525266162379683,
              "gain_rel": 0.17935343250917843,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0037002840642169927,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": -0.007031866882753304,
              "gain_rel": -1.900358664556014,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.006754749693098766,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": -0.0008142519515454243,
              "gain_rel": -0.12054509619761843,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.006947089968658688,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": -0.00032824990384584026,
              "gain_rel": -0.04724998601237595,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007658836827331622,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": -0.00021637655448483208,
              "gain_rel": -0.028251882023737903,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.003950821766906074,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": 0.00010019657633154313,
              "gain_rel": 0.025360945707760443,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.0221928406930607,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": -7.885241108217256e-05,
              "gain_rel": -0.0035530562388450017,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.00836921662487001,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": -5.6147010791167754e-05,
              "gain_rel": -0.006708753436291873,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005626824493715076,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.0009061039050818533,
              "gain_rel": 0.16103290694314937,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003076764782567593,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": -0.0003694910801116031,
              "gain_rel": -0.12009077918633056,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.003850166358219414,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": 0.00014193857514315346,
              "gain_rel": 0.03686556941627732,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.014200235632946291,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": -0.0008711477339940436,
              "gain_rel": -0.0613474139804324,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.0408691809284449,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.0033204012492892843,
              "gain_rel": 0.08124462428309369,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02962590821512188,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.0006438191447390301,
              "gain_rel": 0.02173162557799349,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008285394413842698,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": -4.1392555943188525e-05,
              "gain_rel": -0.004995846169258103,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.00683889569120464,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": -6.197567002469342e-05,
              "gain_rel": -0.009062233556859044,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014963310134185802,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.0001067950932968232,
              "gain_rel": 0.007137130243182936,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.004746981362364095,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": -0.0004517816481644432,
              "gain_rel": -0.09517240824797478,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003354902403566195,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": 0.00019181226883976683,
              "gain_rel": 0.05717372542219832,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0038423535216473748,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": 0.00030185244127466917,
              "gain_rel": 0.07855925790640228,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.013540311814036742,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -0.00042409286625465746,
              "gain_rel": -0.031320760709145266,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.0397709187221491,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": -0.001032553305597518,
              "gain_rel": -0.025962520826114877,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02979660507573613,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": 0.00025245298715687384,
              "gain_rel": 0.008472541972993108,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008249640555020319,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -0.0005307045538123067,
              "gain_rel": -0.06433062753132274,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.005906332912385358,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": -9.715924276833439e-05,
              "gain_rel": -0.016450011235329305,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014959155433441599,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": 3.7376545880540846e-06,
              "gain_rel": 0.0002498573268179603,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.3888888888888889,
          "improved_groups": 7,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "HierMamba_Flow_A",
        "baseline_mae": 0.01959056322860304,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.018334451718719804,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": -0.0025629268344168933,
            "gain_rel": -0.13978748171673436
          },
          "42": {
            "baseline_mae": 0.020846674738486278,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": -0.00046068377151517806,
            "gain_rel": -0.022098669322291604
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.01959056322860304,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": -0.0015118053029660357,
            "gain_rel": -0.07717007853856579
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.01747861666287765,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": -0.0017782653666245929,
            "gain_rel": -0.10173947978396948
          },
          "G2": {
            "baseline_mae": 0.02170250979432843,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.0012453452393074785,
            "gain_rel": -0.05738254474295538
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": 0.0015118053029660357,
        "contrast": "QSR_FULL_A - HierMamba_Flow_A",
        "deterministic_baseline_reused_across_seeds": false,
        "frozen_intervention_comparison": false,
        "gain_abs": -0.0015118053029660357,
        "gain_rel": -0.07717007853856579,
        "improved_batteries": 24,
        "improved_battery_fraction": 0.42105263157894735,
        "improved_battery_fraction_by_seed": {
          "3407": 0.3157894736842105,
          "42": 0.47368421052631576
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.5517241379310345,
          "G2": 0.2857142857142857
        },
        "improved_group_fraction": 0.3333333333333333,
        "improved_groups": 6,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "Mamba_SSMCarry_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "Mamba_SSMCarry_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.0009638874384367359,
          0.0013780497745795655
        ],
        "gain_abs_ci95": [
          -0.0013780497745795655,
          0.0009638874384367359
        ],
        "gain_rel_ci95": [
          -0.06576753864698402,
          0.048076196795462406
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "Mamba_SSMCarry_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Mamba_SSMCarry_A",
          "baseline_mae": 0.021100514655667247,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.020202607263793568,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": -0.0006947712893431296,
              "gain_rel": -0.0343901794590778
            },
            "42": {
              "baseline_mae": 0.021998422047540926,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": 0.00069106353753947,
              "gain_rel": 0.031414232168380456
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.018651808805094858,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": -0.0006050732244073861,
              "gain_rel": -0.03244045822741367
            },
            "G2": {
              "baseline_mae": 0.023549220506239636,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": 0.0006013654726037265,
              "gain_rel": 0.02553653410499884
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.017025953984954833,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": -0.0010731459251420335,
              "gain_rel": -0.06303000267064802
            },
            "G1/42": {
              "baseline_mae": 0.020277663625234883,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": -0.00013700052367273535,
              "gain_rel": -0.006756228242303158
            },
            "G2/3407": {
              "baseline_mae": 0.0233792605426323,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": -0.00031639665354423266,
              "gain_rel": -0.013533219024069662
            },
            "G2/42": {
              "baseline_mae": 0.023719180469846973,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": 0.0015191275987516822,
              "gain_rel": 0.06404637802232983
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -1.85387590182981e-06,
          "gain_rel": -8.785927414959474e-05,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.029341434571904385,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": -0.010462061007141088,
              "gain_rel": -0.35656269571628024,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008730540568178027,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": 0.00023230305687255495,
              "gain_rel": 0.02660809546195536,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.019741104458122168,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": -0.00015937928413303076,
              "gain_rel": -0.008073473521764213,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.019502737294177726,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": 0.0009787043816239377,
              "gain_rel": 0.05018292390761559,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01559871715471841,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.0009451394508219919,
              "gain_rel": -0.06059084483983348,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016168116558297505,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": -0.0001477574796858415,
              "gain_rel": -0.009138818312762108,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.012458116979070812,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.003648196615632612,
              "gain_rel": 0.292836920841364,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.030779088962006505,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": 0.00015625541084947,
              "gain_rel": 0.005076674330495961,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015546422699378181,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.0012532187371369352,
              "gain_rel": 0.08061138960199898,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013417837900448882,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": 0.0007894493098446666,
              "gain_rel": 0.05883580616354415,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.012615189651304638,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": 0.0005886400341388424,
              "gain_rel": 0.046661211635289725,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.016607446728646807,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": 0.0015174448364463303,
              "gain_rel": 0.09137135052968937,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.0327128993388618,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": 0.0002313581368181758,
              "gain_rel": 0.0070723825002979865,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.061338931262432256,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": 0.0011751299493245465,
              "gain_rel": 0.01915797887473577,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03653750550788089,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": 0.001802048938473813,
              "gain_rel": 0.04932052457946599,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.009718269688021646,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": -0.00025534389708542667,
              "gain_rel": -0.02627462555398657,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.014849907715426078,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": -6.743741445706247e-05,
              "gain_rel": -0.004541268252260484,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014144996763133726,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": -0.00036900064007036257,
              "gain_rel": -0.02608700774199492,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.04447574420463528,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": -0.011440048108319202,
              "gain_rel": -0.2572199366846551,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009119753608949458,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": 0.0018852799319235107,
              "gain_rel": 0.2067248757766257,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.017613223874286387,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": 0.0003637159402611473,
              "gain_rel": 0.020650162790023782,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.021038431893566672,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": 0.0019834657899333724,
              "gain_rel": 0.09427821426842631,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.014849582036368958,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.002492954913866004,
              "gain_rel": -0.16788047688886906,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.01578998629046181,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": -0.0002978031550895967,
              "gain_rel": -0.018860254189675223,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.016572053320808057,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.007308467481422788,
              "gain_rel": 0.441011583775572,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03085232642180334,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": 0.000780140365520661,
              "gain_rel": 0.02528627354886715,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.012187870976233991,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.0006767319551587402,
              "gain_rel": 0.05552503439512517,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.014207124939173492,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": -0.009484073905962969,
              "gain_rel": -0.6675575773823462,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008341327527406598,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": -0.001420673818178399,
              "gain_rel": -0.17031747207031214,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.02186898504195795,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": -0.0006824745085272088,
              "gain_rel": -0.03120741576336577,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.01796704269478878,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": -2.605702668549703e-05,
              "gain_rel": -0.0014502679783276017,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.016347852273067863,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": 0.0006026760122220219,
              "gain_rel": 0.03686576084461539,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.0165462468261332,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": 2.2881957179136936e-06,
              "gain_rel": 0.00013829092131635007,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.008344180637333568,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": -1.2074250157563873e-05,
              "gain_rel": -0.0014470264586005262,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03070585150220967,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": -0.00046762954382172095,
              "gain_rel": -0.015229329946706385,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.018904974422522373,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": 0.0018297055191151337,
              "gain_rel": 0.09678434248159155,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.01188982260050376,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.001152911722547282,
              "gain_rel": 0.09696626781449491,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.010120283262028474,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": 0.0010842693547204133,
              "gain_rel": 0.1071382417514553,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.018608933965741363,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": 0.0017151489929927016,
              "gain_rel": 0.09216804122956496,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03264727989383035,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": 0.000301131348741053,
              "gain_rel": 0.009223780655550434,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06261469107927994,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": 0.007495711380359038,
              "gain_rel": 0.11971170425273361,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03522040998479541,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.0014173984776269938,
              "gain_rel": 0.04024366775511364,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.010302419641873527,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": 0.0005476761954089707,
              "gain_rel": 0.053159957995010776,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015865963729677746,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": 0.00011113965717019295,
              "gain_rel": 0.007004910578630846,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01620282007089217,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": -0.00015323874080150346,
              "gain_rel": -0.00945753517789115,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.014945853200394004,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": 0.00042598689714205135,
              "gain_rel": 0.028502012660663725,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.015110096040580803,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": 9.301071355727157e-05,
              "gain_rel": 0.006155534240647779,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.014605959491552255,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": 0.0013197406798999625,
              "gain_rel": 0.09035631521936437,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.032778518783893255,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": 0.00016158492489529858,
              "gain_rel": 0.004929598129818433,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06006317144558457,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.005145451481709945,
              "gain_rel": -0.08566732921140485,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.037854601030966356,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": 0.0021866993993206255,
              "gain_rel": 0.057765749466804066,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.009134119734169766,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": -0.001058363989579824,
              "gain_rel": -0.11586929232168891,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.013833851701174411,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": -0.00024601448608431616,
              "gain_rel": -0.017783513326475157,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01208717345537528,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": -0.0005847625393392217,
              "gain_rel": -0.04837876625979685,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.6111111111111112,
          "improved_groups": 11,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 1,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Mamba_SSMCarry_A",
          "baseline_mae": 0.011893879966210198,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.011860374253947384,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": -6.478218160882974e-05,
              "gain_rel": -0.00546206892141442
            },
            "42": {
              "baseline_mae": 0.011927385678473016,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": 0.0001456180242387639,
              "gain_rel": 0.012208712635291124
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.009770616664499172,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": -7.434810374371166e-05,
              "gain_rel": -0.0076093563279224855
            },
            "G2": {
              "baseline_mae": 0.014017143267921226,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 0.0001551839463736441,
              "gain_rel": 0.011071010933361047
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.00969935672086182,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": -0.00015610747635229696,
              "gain_rel": -0.01609462161717734
            },
            "G1/42": {
              "baseline_mae": 0.009841876608136525,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": 7.411268864875378e-06,
              "gain_rel": 0.0007530341173702887
            },
            "G2/3407": {
              "baseline_mae": 0.014021391787032949,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": 2.6543113134637475e-05,
              "gain_rel": 0.0018930441098710812
            },
            "G2/42": {
              "baseline_mae": 0.014012894748809505,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.00028382477961265244,
              "gain_rel": 0.020254543026291223
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 4.0417921314966215e-05,
          "gain_rel": 0.0033982116373959645,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.012723740950608865,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": -0.0012375612499510493,
              "gain_rel": -0.09726394578096378,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.0068111009538689826,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": -0.00015240626645936835,
              "gain_rel": -0.02237615731900074,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.009400467277186596,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": 7.494578100534013e-05,
              "gain_rel": 0.007972559107484086,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.00853383712885457,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": 0.0005349447120486222,
              "gain_rel": 0.06268513260463686,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007623924118189268,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.00017833277972700325,
              "gain_rel": -0.023391206019684054,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007752985599051693,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": -4.2966321588056716e-05,
              "gain_rel": -0.005541906538987012,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.004408613476094878,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.00048676988387187214,
              "gain_rel": 0.11041337293716431,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022236040396797177,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": -1.831044438197621e-05,
              "gain_rel": -0.000823457956328124,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008444840079840518,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": -0.00013621624851177516,
              "gain_rel": -0.016130115813199345,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005042623385759605,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 8.288158617872441e-05,
              "gain_rel": 0.01643620390386132,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003273778692982179,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": -3.08943057206329e-05,
              "gain_rel": -0.009436894982198808,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0037644949284884755,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": 0.00014013049676399238,
              "gain_rel": 0.037224249049595017,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.014424408786384119,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": -9.348523723174719e-05,
              "gain_rel": -0.00648104463872324,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04011716534623186,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": 0.0009410394927807375,
              "gain_rel": 0.023457277817589568,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029541873759896732,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": 0.00027875318041567856,
              "gain_rel": 0.009435866617035228,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00850688348933613,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -4.668254997312535e-05,
              "gain_rel": -0.00548762070523766,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.006519548974026003,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": 6.73672158344905e-05,
              "gain_rel": 0.010333109867397678,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014963512048185953,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 5.7545638314691894e-05,
              "gain_rel": 0.003845730743516742,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013422803145188551,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": -0.0013612844168576794,
              "gain_rel": -0.10141580727462553,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.006694383288498073,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.0003286420073807632,
              "gain_rel": 0.04909220061322424,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.008235599992715907,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": 0.0003167079473236911,
              "gain_rel": 0.03845596527318081,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.00931461790288289,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": 0.0008858347139151859,
              "gain_rel": 0.09510156220589773,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007578819466854292,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.0007503544564737234,
              "gain_rel": -0.09900677272435014,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007609291855615107,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": -0.00010739860384793853,
              "gain_rel": -0.014114139119093734,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.005015640799510475,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.0010225788056389944,
              "gain_rel": 0.20387799814906957,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022209374711965792,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": -2.7633866249644062e-05,
              "gain_rel": -0.0012442433255338658,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008496358309997632,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": -0.0002403907110457744,
              "gain_rel": -0.028293381973181094,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.012024678756029179,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": -0.0011138380830444175,
              "gain_rel": -0.09262934217564346,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.006927818619239892,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": -0.0006334545402995008,
              "gain_rel": -0.09143636332225487,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.010565334561657286,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": -0.00016681638531301085,
              "gain_rel": -0.01578903009076543,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007753056354826249,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": 0.00018405471018205846,
              "gain_rel": 0.023739632702074336,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007669028769524243,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": 0.00039368889701971513,
              "gain_rel": 0.05133490939350564,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00789667934248828,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": 2.1465960671825102e-05,
              "gain_rel": 0.002718352834251097,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.0038015861526792816,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": -4.9039037895249726e-05,
              "gain_rel": -0.012899625557791975,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02226270608162856,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": -8.987022514311827e-06,
              "gain_rel": -0.00040368059845734657,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008393321849683404,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": -3.20417859777742e-05,
              "gain_rel": -0.00381753333800524,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.004867707602202527,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.00014698701356930487,
              "gain_rel": 0.03019635228352594,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003398870839024268,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": -4.738502365492789e-05,
              "gain_rel": -0.01394140168872406,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0038819258900327103,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": 0.00017369810695644968,
              "gain_rel": 0.04474534338804342,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.015101134927595145,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": 2.9751560654810508e-05,
              "gain_rel": 0.001970153951836019,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.03915555334642889,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.0016067736672732702,
              "gain_rel": 0.04103565216043137,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029170187022439134,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.00018809795205628269,
              "gain_rel": 0.006448294346264854,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008385041646362723,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": 5.825467657683686e-05,
              "gain_rel": 0.006947452264844346,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.007077400330217083,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": 0.00017652896898774986,
              "gain_rel": 0.02494262875508912,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.015078231134983086,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.00022171609409410778,
              "gain_rel": 0.01470438356523817,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005217539169316683,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": 1.877615878814482e-05,
              "gain_rel": 0.0035986617788254854,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003148686546940091,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": -1.440358778633747e-05,
              "gain_rel": -0.004574474966501492,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0036470639669442407,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": 0.00010656288657153509,
              "gain_rel": 0.029218814788384628,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.013747682645173093,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -0.00021672203511830662,
              "gain_rel": -0.015764259381882025,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04107877734603482,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": 0.0002753053182882048,
              "gain_rel": 0.006701886864088446,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029913560497354334,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": 0.0003694084087750779,
              "gain_rel": 0.012349195569940588,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008628725332309536,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -0.0001516197765230893,
              "gain_rel": -0.01757151499021087,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.005961697617834923,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": -4.179453731876885e-05,
              "gain_rel": -0.007010509421634696,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01484879296138882,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": -0.00010662481746472399,
              "gain_rel": -0.007180706050786722,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.5,
          "improved_groups": 9,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "Mamba_SSMCarry_A",
        "baseline_mae": 0.021100514655667247,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.020202607263793568,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": -0.0006947712893431296,
            "gain_rel": -0.0343901794590778
          },
          "42": {
            "baseline_mae": 0.021998422047540926,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": 0.00069106353753947,
            "gain_rel": 0.031414232168380456
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.021100514655667247,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": -1.85387590182981e-06,
            "gain_rel": -8.785927414959474e-05
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.018651808805094858,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": -0.0006050732244073861,
            "gain_rel": -0.03244045822741367
          },
          "G2": {
            "baseline_mae": 0.023549220506239636,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": 0.0006013654726037265,
            "gain_rel": 0.02553653410499884
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": 1.85387590182981e-06,
        "contrast": "QSR_FULL_A - Mamba_SSMCarry_A",
        "deterministic_baseline_reused_across_seeds": false,
        "frozen_intervention_comparison": false,
        "gain_abs": -1.85387590182981e-06,
        "gain_rel": -8.785927414959474e-05,
        "improved_batteries": 37,
        "improved_battery_fraction": 0.6491228070175439,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5263157894736842,
          "42": 0.7719298245614035
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.6206896551724138,
          "G2": 0.6785714285714286
        },
        "improved_group_fraction": 0.6111111111111112,
        "improved_groups": 11,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "QSR_BYPASS_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "QSR_BYPASS_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.0027307997455420256,
          0.00042012952664656435
        ],
        "gain_abs_ci95": [
          -0.00042012952664656435,
          0.0027307997455420256
        ],
        "gain_rel_ci95": [
          -0.024153533718113556,
          0.10854811431360191
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": true,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "QSR_BYPASS_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_BYPASS_A",
          "baseline_mae": 0.02219054559480288,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.0208350926078663,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": -6.228594527039888e-05,
              "gain_rel": -0.0029894729264069984
            },
            "42": {
              "baseline_mae": 0.02354599858173946,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": 0.0022386400717380045,
              "gain_rel": 0.0950751807771758
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.021743604286975804,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": 0.00248672225747356,
              "gain_rel": 0.11436568770537649
            },
            "G2": {
              "baseline_mae": 0.022637486902629955,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": -0.00031036813100595445,
              "gain_rel": -0.013710361593622692
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018205227437825808,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": 0.0001061275277289414,
              "gain_rel": 0.005829508479989409
            },
            "G1/42": {
              "baseline_mae": 0.0252819811361258,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": 0.004867316987218182,
              "gain_rel": 0.19252118578093552
            },
            "G2/3407": {
              "baseline_mae": 0.02346495777790679,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": -0.00023069941826974263,
              "gain_rel": -0.009831657080029163
            },
            "G2/42": {
              "baseline_mae": 0.02181001602735312,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": -0.00039003684374216974,
              "gain_rel": -0.01788338180279205
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0010881770632338028,
          "gain_rel": 0.049037868788979144,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.0522566995701736,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": 0.012453203991128127,
              "gain_rel": 0.23830827613606131,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009985906014288306,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": 0.0014876685029828335,
              "gain_rel": 0.14897681801272786,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.02068565667645027,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": 0.0007851729341950726,
              "gain_rel": 0.03795736081653904,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.018495819409631298,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": -2.8213502922491e-05,
              "gain_rel": -0.0015253989184063632,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.0138787713387548,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.0026650852667856016,
              "gain_rel": -0.19202602317855555,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016482794677377077,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": 0.0001669206393937299,
              "gain_rel": 0.01012696224523329,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.014948056302881173,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.0061381359394429725,
              "gain_rel": 0.4106310422619878,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03313080559916305,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": 0.0025079720480060165,
              "gain_rel": 0.07569909643456943,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015827928994062684,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.0015347250318214385,
              "gain_rel": 0.09696309810317819,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012972953051725536,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": 0.0003445644611213203,
              "gain_rel": 0.02656021799720378,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.012509343518201734,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": 0.000482793901035939,
              "gain_rel": 0.0385946632877616,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.008632274196134774,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": -0.006457727696065703,
              "gain_rel": -0.7480911228419094,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03263609582569764,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": 0.00015455462365401157,
              "gain_rel": 0.0047356958528205866,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.062296907066148134,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": 0.002133105753040425,
              "gain_rel": 0.034240957593214855,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03648744309558208,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": 0.0017519865261750034,
              "gain_rel": 0.048016149599343534,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.009129640472422892,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": -0.000843973112684181,
              "gain_rel": -0.09244319261349852,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.017001111295850916,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": 0.002083766165967775,
              "gain_rel": 0.12256646813883947,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.012071613601905892,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": -0.0024423838012981973,
              "gain_rel": -0.20232455095419793,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.07987654014401294,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": 0.023960747831058456,
              "gain_rel": 0.29997227956867645,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009604359475070705,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": 0.0023698857980447574,
              "gain_rel": 0.2467510513528869,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.01883334288959199,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": 0.00158383495556675,
              "gain_rel": 0.08409738859700985,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.018889669484153267,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": -0.00016529661948003205,
              "gain_rel": -0.008750635876329177,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.012083766997228068,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.005258769953006894,
              "gain_rel": -0.4351929290107314,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016480967023696932,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": 0.000393177578145526,
              "gain_rel": 0.02385646288717167,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.02155028315842734,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.012286697319042071,
              "gain_rel": 0.5701408760486425,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03579814553610709,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": 0.005725959479824412,
              "gain_rel": 0.15995128781319234,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.014420755516843891,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.00290961649576864,
              "gain_rel": 0.20176588476034543,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.02463685899633426,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": 0.0009456601511977983,
              "gain_rel": 0.03838395760346333,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.010367452553505907,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": 0.0006054512079209096,
              "gain_rel": 0.05839922630908664,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.022537970463308552,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": -1.3489087176608155e-05,
              "gain_rel": -0.0005985049629277032,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.018101969335109328,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": 0.00010886961363505004,
              "gain_rel": 0.006014241413164593,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01567377568028153,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": -7.140058056431114e-05,
              "gain_rel": -0.004555416768796621,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.01648462233105722,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": -5.9336299358066225e-05,
              "gain_rel": -0.003599494011232271,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.008345829447335007,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": -1.042544015612476e-05,
              "gain_rel": -0.0012491796318044597,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.03046346566221901,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": -0.000710015383812379,
              "gain_rel": -0.02330711126846427,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.017235102471281478,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": 0.0001598335678742388,
              "gain_rel": 0.009273723097415082,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.011820820073732231,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.0010839091957757525,
              "gain_rel": 0.09169492378827197,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.010313135354711884,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": 0.0012771214474038232,
              "gain_rel": 0.12383445028871162,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.004920999522455571,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": -0.01197278545029309,
              "gain_rel": -2.432998701921981,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03254184295775413,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": 0.00019569441266482912,
              "gain_rel": 0.006013624149034212,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.05965477754966124,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": 0.0045357978507403335,
              "gain_rel": 0.07603410886855433,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.037387828187348766,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.003584816680180347,
              "gain_rel": 0.09588191809957476,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00833221365142636,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": -0.0014225297950381955,
              "gain_rel": -0.1707265145313068,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.019696705827445846,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": 0.003941881754938294,
              "gain_rel": 0.20012898549998062,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.011621821121642074,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": -0.0047342376900516,
              "gain_rel": -0.40735764563055743,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.014125086029718839,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": -0.00039478027353311365,
              "gain_rel": -0.027948875688438676,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.014705551681691586,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": -0.0003115336453319451,
              "gain_rel": -0.02118476423565969,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.012343548869813979,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": -0.0009426699418383141,
              "gain_rel": -0.07636944219045494,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03273034869364115,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": 0.00011341483464319402,
              "gain_rel": 0.0034651276008320756,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06493903658263503,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.0002695863446594837,
              "gain_rel": -0.004151375795611545,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.0355870580038154,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": -8.084362783033344e-05,
              "gain_rel": -0.0022717142794345616,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.009927067293419424,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": -0.00026541643033016656,
              "gain_rel": -0.02673664058932179,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.014305516764255986,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": 0.00022565057699725811,
              "gain_rel": 0.015773675339088244,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.012521406082169707,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": -0.00015052991254479488,
              "gain_rel": -0.012021805822522377,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.7222222222222222,
          "improved_groups": 13,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_BYPASS_A",
          "baseline_mae": 0.012168219353218188,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.01193677342982145,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": 1.1616994265236866e-05,
              "gain_rel": 0.0009732105860545459
            },
            "42": {
              "baseline_mae": 0.012399665276614926,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": 0.000617897622380674,
              "gain_rel": 0.049831798568465736
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.010173203521374309,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": 0.0003282387531314251,
              "gain_rel": 0.03226503356998435
            },
            "G2": {
              "baseline_mae": 0.014163235185062066,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 0.00030127586351448403,
              "gain_rel": 0.021271684016956737
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.00988487260462822,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": 2.9408407414104054e-05,
              "gain_rel": 0.00297509220304313
            },
            "G1/42": {
              "baseline_mae": 0.010461534438120397,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": 0.0006270690988487478,
              "gain_rel": 0.059940451619008586
            },
            "G2/3407": {
              "baseline_mae": 0.013988674255014679,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": -6.174418883632057e-06,
              "gain_rel": -0.000441386994297808
            },
            "G2/42": {
              "baseline_mae": 0.014337796115109455,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.0006087261459126019,
              "gain_rel": 0.042456047012072805
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0003147573083229563,
          "gain_rel": 0.025867162580341788,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.015397736216649641,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": 0.001436434016089727,
              "gain_rel": 0.09328864944033166,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.0073622110008568905,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": 0.0003987037805285396,
              "gain_rel": 0.05415544059822985,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.009792610238907234,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": 0.00046708874272597886,
              "gain_rel": 0.04769808369071796,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.008035820683841278,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": 3.692826703532992e-05,
              "gain_rel": 0.004595456828645595,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.006778683155826068,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.0010235737420902034,
              "gain_rel": -0.15099890621240697,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00786755513257826,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": 7.160321193850922e-05,
              "gain_rel": 0.009101075331777725,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.004985006071302808,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.0010631624790798013,
              "gain_rel": 0.21327205300713883,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022284788870421686,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": 3.0438029242532694e-05,
              "gain_rel": 0.0013658657221084422,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.009054420321984915,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": 0.0004733639936326216,
              "gain_rel": 0.05227987842393984,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.0051825417672191655,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.0002227999676382847,
              "gain_rel": 0.042990481822558296,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0032431321807116177,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": -6.154081799119443e-05,
              "gain_rel": -0.018975735357690836,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0025274056110864617,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": -0.0010969588206380214,
              "gain_rel": -0.4340256331734854,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.015301713502516886,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": 0.0007838194789010194,
              "gain_rel": 0.05122429450610833,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04079346942488925,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": 0.0016173435714381262,
              "gain_rel": 0.039647119851280395,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02948894261418073,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": 0.00022582203469967768,
              "gain_rel": 0.007657854594999405,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008507255999266446,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -4.631004004281014e-05,
              "gain_rel": -0.005443593098268503,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.007461023121537301,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": 0.0010088413633457883,
              "gain_rel": 0.1352148823173627,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014963632444150742,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 5.7666034279479916e-05,
              "gain_rel": 0.003853745706111718,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.017594972584876436,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": 0.0028108850228302056,
              "gain_rel": 0.15975501008999984,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.007009664163365457,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.0006439228822481477,
              "gain_rel": 0.09186215876268022,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.008801160303558228,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": 0.0008822682581660114,
              "gain_rel": 0.10024453909893205,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.008444249495064709,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": 1.5466306097004084e-05,
              "gain_rel": 0.0018315785323542912,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.0062842691780162436,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.0020449047453117717,
              "gain_rel": -0.32540056566407094,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00788762983111864,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": 0.00017093937165559361,
              "gain_rel": 0.021671829854539543,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.006135649274092267,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.0021425872802207863,
              "gain_rel": 0.3492030239192199,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022286619167622566,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": 4.9610589407129285e-05,
              "gain_rel": 0.0022260258065163285,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.009709595945369026,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": 0.000972846924325619,
              "gain_rel": 0.10019437778866756,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013200499848422845,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": 6.198300934924864e-05,
              "gain_rel": 0.004695504720349978,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.007714757838348324,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": 0.00015348467880893155,
              "gain_rel": 0.01989494447200841,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.010784060174256241,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": 5.190922728594456e-05,
              "gain_rel": 0.004813514246689991,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007627391872617847,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": 5.8390227973656623e-05,
              "gain_rel": 0.007655333428360504,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007273097133635893,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": -2.2427388686350677e-06,
              "gain_rel": -0.00030836091247332214,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007847480434037877,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": -2.7732947778576905e-05,
              "gain_rel": -0.00353399387379002,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.003834362868513349,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": -1.626232206118237e-05,
              "gain_rel": -0.004241205806243258,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02228295857322081,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": 1.1265469077936102e-05,
              "gain_rel": 0.0005055643325332349,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008399244698600802,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": -2.6118937060375796e-05,
              "gain_rel": -0.003109676881389924,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005282001577602491,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.0005612809889692684,
              "gain_rel": 0.10626293474604276,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003340451214730231,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": -0.00010580464794896502,
              "gain_rel": -0.03167375936592136,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0017608979889920636,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": -0.001947329794084197,
              "gain_rel": -1.1058731432812,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01642509835285781,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": 0.0013537149859174768,
              "gain_rel": 0.08241746605322112,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04078237461094809,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.003233594931792469,
              "gain_rel": 0.07928903019110628,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029445538615731084,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.00046344954534823304,
              "gain_rel": 0.015739211002261586,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00828322173150449,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": -4.356523828139697e-05,
              "gain_rel": -0.005259455764138306,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.008740399241349697,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": 0.0018395278801203634,
              "gain_rel": 0.21046268360577802,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01498018170226914,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.00012366666138016215,
              "gain_rel": 0.008255351225908668,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005083081956835841,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": -0.00011568105369269728,
              "gain_rel": -0.022758054006413734,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003145813146693004,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": -1.727698803342427e-05,
              "gain_rel": -0.00549205792835677,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0032939132331808595,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": -0.0002465878471918461,
              "gain_rel": -0.07486167052242651,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01417832865217596,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": 0.00021392397188456022,
              "gain_rel": 0.015088095157938741,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.040804564238830415,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": 1.092211083797423e-06,
              "gain_rel": 2.6766885130905376e-05,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029532346612630378,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": -1.180547594887768e-05,
              "gain_rel": -0.00039974730432795075,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008731290267028404,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -4.905484180422158e-05,
              "gain_rel": -0.005618280953213212,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.006181647001724905,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": 0.00017815484657121312,
              "gain_rel": 0.028819964407786697,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014947083186032342,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": -8.334592821202316e-06,
              "gain_rel": -0.000557606639199732,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.7777777777777778,
          "improved_groups": 14,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "QSR_BYPASS_A",
        "baseline_mae": 0.02219054559480288,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.0208350926078663,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": -6.228594527039888e-05,
            "gain_rel": -0.0029894729264069984
          },
          "42": {
            "baseline_mae": 0.02354599858173946,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": 0.0022386400717380045,
            "gain_rel": 0.0950751807771758
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.02219054559480288,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": 0.0010881770632338028,
            "gain_rel": 0.049037868788979144
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.021743604286975804,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": 0.00248672225747356,
            "gain_rel": 0.11436568770537649
          },
          "G2": {
            "baseline_mae": 0.022637486902629955,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.00031036813100595445,
            "gain_rel": -0.013710361593622692
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": -0.0010881770632338028,
        "contrast": "QSR_FULL_A - QSR_BYPASS_A",
        "deterministic_baseline_reused_across_seeds": false,
        "frozen_intervention_comparison": false,
        "gain_abs": 0.0010881770632338028,
        "gain_rel": 0.049037868788979144,
        "improved_batteries": 41,
        "improved_battery_fraction": 0.7192982456140351,
        "improved_battery_fraction_by_seed": {
          "3407": 0.47368421052631576,
          "42": 0.6842105263157895
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.8275862068965517,
          "G2": 0.6071428571428571
        },
        "improved_group_fraction": 0.7222222222222222,
        "improved_groups": 13,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "QSR_PROJECTED_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "QSR_PROJECTED_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.00018924554976247442,
          0.0003653596460790264
        ],
        "gain_abs_ci95": [
          -0.0003653596460790264,
          0.00018924554976247442
        ],
        "gain_rel_ci95": [
          -0.02014781511191872,
          0.007385953550527718
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": true,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "QSR_PROJECTED_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_PROJECTED_A",
          "baseline_mae": 0.02102779086139053,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.020953102484941463,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": 5.572393180476587e-05,
              "gain_rel": 0.0026594597074496933
            },
            "42": {
              "baseline_mae": 0.021102479237839596,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": -0.00020487927216186058,
              "gain_rel": -0.009708777336194904
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.019363990670522406,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": 0.00010710864102016215,
              "gain_rel": 0.005531330955618177
            },
            "G2": {
              "baseline_mae": 0.022691591052258653,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": -0.00025626398137725687,
              "gain_rel": -0.01129334566214779
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018101376004504142,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": 2.276094407276108e-06,
              "gain_rel": 0.00012574151306009833
            },
            "G1/42": {
              "baseline_mae": 0.02062660533654067,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": 0.00021194118763305167,
              "gain_rel": 0.01027513660997776
            },
            "G2/3407": {
              "baseline_mae": 0.02380482896537878,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": 0.00010917176920224869,
              "gain_rel": 0.004586118613203468
            },
            "G2/42": {
              "baseline_mae": 0.02157835313913852,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": -0.0006216997319567694,
              "gain_rel": -0.02881126877236701
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": -7.457767017854736e-05,
          "gain_rel": -0.0035466241161586135,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.04038803290922766,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": 0.0005845373301821902,
              "gain_rel": 0.014473032927747216,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008191079406284727,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": -0.00030715810502074566,
              "gain_rel": -0.03749909990923468,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.020053014066910825,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": 0.00015253032465562671,
              "gain_rel": 0.0076063540446677635,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.018844087997437243,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": 0.0003200550848834541,
              "gain_rel": 0.016984376475368875,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.016730231479860806,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": 0.00018637487432040384,
              "gain_rel": 0.011140005716283997,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016290528696803752,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": -2.5345341179594527e-05,
              "gain_rel": -0.0015558329414175093,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.008789059941845347,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": -2.086042159285366e-05,
              "gain_rel": -0.0023734531031624545,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.030448749655443027,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": -0.0001740838957140084,
              "gain_rel": -0.005717275674171702,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.01454113188088827,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.000247927918647025,
              "gain_rel": 0.017050111413464457,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.011903084851932151,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": -0.0007253037386720645,
              "gain_rel": -0.060934097983375346,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.011888299652821146,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": -0.00013824996434464928,
              "gain_rel": -0.011629078033193919,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.012946293829832464,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": -0.002143708062368013,
              "gain_rel": -0.16558469091966796,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03246527116651361,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": -1.6270035530015214e-05,
              "gain_rel": -0.0005011519985946393,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.060971891379291904,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": 0.0008080900661841944,
              "gain_rel": 0.013253485301239137,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03518901333818687,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": 0.00045355676877979756,
              "gain_rel": 0.012889158454681676,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00938387321181452,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": -0.0005897403732925532,
              "gain_rel": -0.06284615744275572,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015356691578898645,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": 0.0004393464490155038,
              "gain_rel": 0.02860944668701961,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014119900461036533,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": -0.0003940969421675558,
              "gain_rel": -0.027910745068993596,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.05672035331561784,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": 0.0008045610026633579,
              "gain_rel": 0.014184696597117697,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.007032043800608447,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": -0.0002024298764175007,
              "gain_rel": -0.028786776953804737,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.017429007392247717,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": 0.00017949945822247695,
              "gain_rel": 0.010298891622612822,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.019330610313329107,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": 0.00027564420969580783,
              "gain_rel": 0.014259467509194051,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.017454916689259515,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": 0.00011237973902455262,
              "gain_rel": 0.006438285614602957,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016079189529775172,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": -8.599915776234118e-06,
              "gain_rel": -0.0005348475904403601,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.009204722028709807,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": -5.88638106754618e-05,
              "gain_rel": -0.006394957989156412,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.030789733920375553,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": 0.0007175478640928726,
              "gain_rel": 0.023304776389055603,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.011598871038942889,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 8.773201786763801e-05,
              "gain_rel": 0.007563841133596553,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.024055712502837483,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": 0.00036451365770102245,
              "gain_rel": 0.015152893835841544,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.009350115011961008,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": -0.00041188633362398974,
              "gain_rel": -0.044051472425428964,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.022677020741573937,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": 0.00012556119108877647,
              "gain_rel": 0.005536935055079096,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.01835756568154538,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": 0.0003644659600711003,
              "gain_rel": 0.01985371951780585,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.016005546270462096,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": 0.00026037000961625506,
              "gain_rel": 0.016267486608486616,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.016501867863832335,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": -4.2090766582951467e-05,
              "gain_rel": -0.0025506668051319893,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.008373397854980888,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": 1.7142967489756217e-05,
              "gain_rel": 0.0020473131441567393,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.0301077653905105,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": -0.0010657156555208894,
              "gain_rel": -0.03539670386354168,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.017483392722833654,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": 0.00040812381942641543,
              "gain_rel": 0.023343513807442973,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.009058835385236866,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": -0.0016780754927196127,
              "gain_rel": -0.1852418574085542,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008401101327165744,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": -0.0006349125801423175,
              "gain_rel": -0.07557492231277685,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.012342276110265279,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": -0.004551508862483383,
              "gain_rel": -0.3687738648706632,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03227267468068397,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": -7.347386440532955e-05,
              "gain_rel": -0.0022766586634762427,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.056530216866287925,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": 0.0014112371673670188,
              "gain_rel": 0.024964297779098334,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03475470705016851,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.0009516955430000917,
              "gain_rel": 0.02738321291634876,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008519507464429097,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": -0.0012352359820354594,
              "gain_rel": -0.1449891307910526,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.016736633151637145,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": 0.000981809079129592,
              "gain_rel": 0.05866228113110989,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.015589226216372156,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": -0.000766832595321518,
              "gain_rel": -0.04918990748342424,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.014747334318627438,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": 0.00022746801537548537,
              "gain_rel": 0.015424347916773629,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.015375497978476548,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": 0.0003584126514530172,
              "gain_rel": 0.023310636959839776,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.013550311549399651,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": 0.0002640927377473585,
              "gain_rel": 0.019489790827655114,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.03265786765234326,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": 4.093379334530606e-05,
              "gain_rel": 0.0012534129227622422,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06541356589229588,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": 0.0002049429650013701,
              "gain_rel": 0.003133034596199981,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.03562331962620524,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": -4.458200544048968e-05,
              "gain_rel": -0.0012514837445888746,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.010248238959199943,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": 5.5755235450353005e-05,
              "gain_rel": 0.005440469886809284,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.013976750006160145,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": -0.00010311618109858263,
              "gain_rel": -0.007377693745193622,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.012650574705700912,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": -2.1361289013590093e-05,
              "gain_rel": -0.0016885627341470695,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.4444444444444444,
          "improved_groups": 8,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "QSR_PROJECTED_A",
          "baseline_mae": 0.011907816803178142,
          "baseline_model_seed_count": 2,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.011937048188208187,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": 1.1891752651973717e-05,
              "gain_rel": 0.00099620546591416
            },
            "42": {
              "baseline_mae": 0.011878585418148097,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": 9.681776391384442e-05,
              "gain_rel": 0.008150613941448474
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.009861516538972617,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": 1.6551770729733573e-05,
              "gain_rel": 0.0016784204198533902
            },
            "G2": {
              "baseline_mae": 0.013954117067383667,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 9.215774583608456e-05,
              "gain_rel": 0.0066043408831286034
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.009883145956160695,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": 2.768175894657908e-05,
              "gain_rel": 0.0028009056093443157
            },
            "G1/42": {
              "baseline_mae": 0.009839887121784538,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": 5.421782512888065e-06,
              "gain_rel": 0.0005510004785405287
            },
            "G2/3407": {
              "baseline_mae": 0.013990950420255681,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": -3.898253642629912e-06,
              "gain_rel": -0.0002786267927149636
            },
            "G2/42": {
              "baseline_mae": 0.013917283714511654,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.00018821374531480077,
              "gain_rel": 0.013523741354683236
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": false,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 5.4354758282909935e-05,
          "gain_rel": 0.004564628359784885,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.013948584246410212,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": -1.2717954149702587e-05,
              "gain_rel": -0.0009117738348947968,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.006847755912113764,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": -0.00011575130821458654,
              "gain_rel": -0.016903538867356686,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.009440433636563066,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": 0.00011491214038181034,
              "gain_rel": 0.012172337077478347,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.00813482863657834,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": 0.0001359362197723927,
              "gain_rel": 0.016710397458300975,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007888879571004934,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": 8.662267308866267e-05,
              "gain_rel": 0.010980351811559996,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007786889921230984,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": -9.061999408766126e-06,
              "gain_rel": -0.0011637508042920386,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.003906321185272493,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": -1.552240695051367e-05,
              "gain_rel": -0.003973663765548986,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02225289557587948,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": -1.4552652996720206e-06,
              "gain_rel": -6.539667139989738e-05,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008547060165700272,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": -3.399616265202174e-05,
              "gain_rel": -0.003977527008461908,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005147407684496523,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.00018766588491564255,
              "gain_rel": 0.03645832939964585,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.0033941815557989165,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": 8.950855709610435e-05,
              "gain_rel": 0.026371175384881845,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0032298567292547192,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": -0.0003945077024697639,
              "gain_rel": -0.12214402542889123,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01520807524628409,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": 0.0006901812226682239,
              "gain_rel": 0.04538254917149107,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.039258235477211106,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": 8.210962375998498e-05,
              "gain_rel": 0.0020915260903065433,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029423937642042895,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": 0.00016081706256184172,
              "gain_rel": 0.005465518059420284,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008416391406737236,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -0.0001371746325720194,
              "gain_rel": -0.016298509176060003,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.006643232565724494,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": 0.00019105080753298136,
              "gain_rel": 0.02875871131152336,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01486573529890303,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": -4.023111096823108e-05,
              "gain_rel": -0.002706298084777536,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.014756816883533324,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": -2.7270678512906696e-05,
              "gain_rel": -0.0018480054830345698,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.006300623650573364,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": -6.511763054394513e-05,
              "gain_rel": -0.010335108737691284,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0080126244401003,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": 9.373239470808307e-05,
              "gain_rel": 0.011698089110352684,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.008528131873885918,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": 9.934868491821326e-05,
              "gain_rel": 0.011649524935517228,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.00837508642269755,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": 4.5912499369533954e-05,
              "gain_rel": 0.00548203290715965,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.0077168758217200225,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": 1.8536225697678849e-07,
              "gain_rel": 2.402037576593696e-05,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.003969291280078371,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": -2.3770713793109903e-05,
              "gain_rel": -0.005988654426147473,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.022218880968733742,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": -1.8127609481694007e-05,
              "gain_rel": -0.0008158650972208302,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.00868065275473825,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": -5.6096266305157017e-05,
              "gain_rel": -0.006462217518669597,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.0131403516092871,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": 1.8347702135032562e-06,
              "gain_rel": 0.00013962870005750154,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.0073948881736541645,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": -0.00016638498588522795,
              "gain_rel": -0.02250000026748332,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.010868242833025833,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": 0.00013609188605553588,
              "gain_rel": 0.012521976932829212,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007741525399270762,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": 0.00017252375462657212,
              "gain_rel": 0.022285498752329037,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.007402672719312318,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": 0.00012733284680778965,
              "gain_rel": 0.017200928858518875,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.007856904020741944,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": -1.830936107450991e-05,
              "gain_rel": -0.0023303531551580434,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.003843351090466615,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": -7.2741001079161365e-06,
              "gain_rel": -0.0018926452298254645,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.02228691018302522,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": 1.5217078882346496e-05,
              "gain_rel": 0.0006827810027222416,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008413467576662293,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": -1.1896058998884726e-05,
              "gain_rel": -0.0014139305691130994,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.005060505412906935,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.00033978482427371275,
              "gain_rel": 0.06714444438831817,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003618196736004247,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": 0.00017194087332505093,
              "gain_rel": 0.047521150968405805,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0028882570874024047,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": -0.0008199706956738559,
              "gain_rel": -0.28389809870121646,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.016542263915045916,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": 0.0014708805481055808,
              "gain_rel": 0.08891652047503307,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.037680609722083785,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.0001318300429281674,
              "gain_rel": 0.00349861756220215,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029305353100628716,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.00032326403024586503,
              "gain_rel": 0.011030886716697835,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008056262609105401,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": -0.0002705243606804849,
              "gain_rel": -0.03357938709380341,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.007325145088066628,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": 0.00042427372683729453,
              "gain_rel": 0.05792018065669138,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.014778959759360851,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": -7.755528152812718e-05,
              "gain_rel": -0.005247682028432645,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.0052343099560861125,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": 3.5546945557574094e-05,
              "gain_rel": 0.006791142644550966,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.003170166375593586,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": 7.076240867157774e-06,
              "gain_rel": 0.002232135487158086,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.0035714563711070338,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": 3.095529073432815e-05,
              "gain_rel": 0.008667413939242112,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.013873886577522265,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -9.051810276913472e-05,
              "gain_rel": -0.006524350783996415,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04083586123233843,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": 3.2389204591809495e-05,
              "gain_rel": 0.0007931559079292805,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.02954252218345707,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": -1.6299051221850547e-06,
              "gain_rel": -5.517149524551268e-05,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.008776520204369071,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -3.824904463553894e-06,
              "gain_rel": -0.00043581104748665695,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.00596132004338236,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": -4.2172111771331816e-05,
              "gain_rel": -0.007074290839014242,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.01495251083844521,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": -2.9069404083349737e-06,
              "gain_rel": -0.0001944115232380091,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.5,
          "improved_groups": 9,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 3,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "QSR_PROJECTED_A",
        "baseline_mae": 0.02102779086139053,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.020953102484941463,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": 5.572393180476587e-05,
            "gain_rel": 0.0026594597074496933
          },
          "42": {
            "baseline_mae": 0.021102479237839596,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": -0.00020487927216186058,
            "gain_rel": -0.009708777336194904
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.02102779086139053,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": -7.457767017854736e-05,
            "gain_rel": -0.0035466241161586135
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.019363990670522406,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": 0.00010710864102016215,
            "gain_rel": 0.005531330955618177
          },
          "G2": {
            "baseline_mae": 0.022691591052258653,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": -0.00025626398137725687,
            "gain_rel": -0.01129334566214779
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": 7.457767017854736e-05,
        "contrast": "QSR_FULL_A - QSR_PROJECTED_A",
        "deterministic_baseline_reused_across_seeds": false,
        "frozen_intervention_comparison": false,
        "gain_abs": -7.457767017854736e-05,
        "gain_rel": -0.0035466241161586135,
        "improved_batteries": 31,
        "improved_battery_fraction": 0.543859649122807,
        "improved_battery_fraction_by_seed": {
          "3407": 0.6666666666666666,
          "42": 0.5087719298245614
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.6551724137931034,
          "G2": 0.42857142857142855
        },
        "improved_group_fraction": 0.4444444444444444,
        "improved_groups": 8,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "Ridge_RAW_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "Ridge_RAW_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.0038985222872506093,
          0.003519336572020215
        ],
        "gain_abs_ci95": [
          -0.003519336572020215,
          0.0038985222872506093
        ],
        "gain_rel_ci95": [
          -0.1596519001374136,
          0.18689841683980846
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": false,
        "full_positive_at_least_3_of_4_split_seed": false,
        "full_positive_each_G": false,
        "full_relative_gain_at_least_2_percent": false,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": false
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "Ridge_RAW_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_RAW_A",
          "baseline_mae": 0.021356059099578058,
          "baseline_model_seed_count": 1,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.021356059099578058,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": 0.0004586805464413604,
              "gain_rel": 0.021477770983056643
            },
            "42": {
              "baseline_mae": 0.021356059099578058,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": 4.870058957660156e-05,
              "gain_rel": 0.0022804108824349416
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.018062177347778326,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": -0.0011947046817239182,
              "gain_rel": -0.06614400128624962
            },
            "G2": {
              "baseline_mae": 0.02464994085137779,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": 0.0017020858177418802,
              "gain_rel": 0.06905030028283997
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.018062177347778326,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": -3.6922562318540686e-05,
              "gain_rel": -0.002044192214903826
            },
            "G1/42": {
              "baseline_mae": 0.018062177347778326,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": -0.0023524868011292922,
              "gain_rel": -0.13024381035759522
            },
            "G2/3407": {
              "baseline_mae": 0.02464994085137779,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": 0.000954283655201258,
              "gain_rel": 0.03871342576255793
            },
            "G2/42": {
              "baseline_mae": 0.02464994085137779,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": 0.002449887980282499,
              "gain_rel": 0.09938717480312186
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.000253690568008981,
          "gain_rel": 0.011879090932745792,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.02895401912619975,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": -0.010849476452845723,
              "gain_rel": -0.3747140044895636,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008014248287195349,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": -0.00048398922411012346,
              "gain_rel": -0.06039109430679985,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.017419453506463893,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": -0.0024810302357913053,
              "gain_rel": -0.14242870678294595,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.022822682070002608,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": 0.0042986491574488195,
              "gain_rel": 0.18834986809454898,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01093855505774336,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.005605301547797042,
              "gain_rel": -0.5124352821928772,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.019233840735655008,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": 0.002917966697671661,
              "gain_rel": 0.15171003741662675,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.014889104351988794,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.006079183988550594,
              "gain_rel": 0.4082974935788246,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.024377997231297598,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": -0.006244836319859438,
              "gain_rel": -0.256166913984305,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015909695763458565,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.0016164918012173193,
              "gain_rel": 0.10160419314428892,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012879188394169093,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": 0.0002507998035648773,
              "gain_rel": 0.019473261504461267,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.00836006028042745,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": -0.0036664893367383457,
              "gain_rel": -0.43857211715593974,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.011503991641607026,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": -0.003586010250593451,
              "gain_rel": -0.31171878095110567,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02703169661882012,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": -0.0054498445832235065,
              "gain_rel": -0.20160941653322614,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04312268085241755,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": -0.01704112046069016,
              "gain_rel": -0.3951776680817097,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04060419194762204,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": 0.005868735378214966,
              "gain_rel": 0.14453520921646282,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.02146464731949661,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": 0.011491033734389536,
              "gain_rel": 0.5353469620696766,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.027768555694071582,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": 0.01285121056418844,
              "gain_rel": 0.4627972266822684,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.029114454913768628,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": 0.01460045751056454,
              "gain_rel": 0.5014848312911323,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.02895401912619975,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": -0.02696177318675473,
              "gain_rel": -0.9311927670296285,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008014248287195349,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": 0.0007797746101694016,
              "gain_rel": 0.09729853408900188,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.017419453506463893,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": 0.00016994557243865324,
              "gain_rel": 0.00975607945310058,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.022822682070002608,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": 0.003767715966369309,
              "gain_rel": 0.16508646769966936,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01093855505774336,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.006403981892491603,
              "gain_rel": -0.5854504419172119,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.019233840735655008,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": 0.0031460512901036013,
              "gain_rel": 0.16356854220340733,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.014889104351988794,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.005625518512603525,
              "gain_rel": 0.3778278652370452,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.024377997231297598,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": -0.005694188824985083,
              "gain_rel": -0.2335790250100866,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015909695763458565,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.004398556742383314,
              "gain_rel": 0.27647019828537084,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.02895401912619975,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": 0.005262820281063289,
              "gain_rel": 0.18176475805050143,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008014248287195349,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": -0.0017477530583896485,
              "gain_rel": -0.21808072270260156,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.017419453506463893,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": -0.005132006044021267,
              "gain_rel": -0.29461349301899264,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.022822682070002608,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": 0.00482958234852833,
              "gain_rel": 0.2116132684894286,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.01093855505774336,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": -0.0048066212031024815,
              "gain_rel": -0.43942012246854245,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.019233840735655008,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": 0.002689882105239721,
              "gain_rel": 0.13985153262984618,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.014889104351988794,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": 0.006532849464497663,
              "gain_rel": 0.438767121920604,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.024377997231297598,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": -0.006795483814733792,
              "gain_rel": -0.27875480295852345,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.015909695763458565,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": -0.0011655731399486738,
              "gain_rel": -0.0732618119967929,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012879188394169093,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.002142277516212614,
              "gain_rel": 0.16633637544913202,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.00836006028042745,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": -0.0006759536268806116,
              "gain_rel": -0.08085511398322719,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.011503991641607026,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": -0.005389793331141635,
              "gain_rel": -0.4685150597335378,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02703169661882012,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": -0.005314451926269177,
              "gain_rel": -0.19660075359713555,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04312268085241755,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": -0.011996298846503356,
              "gain_rel": -0.2781900060332362,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04060419194762204,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.006801180440453622,
              "gain_rel": 0.16749946530710183,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.02146464731949661,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": 0.011709903873032054,
              "gain_rel": 0.545543735181514,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.027768555694071582,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": 0.012013731621564029,
              "gain_rel": 0.43263797202563503,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.029114454913768628,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": 0.012758396102074954,
              "gain_rel": 0.43821518004932086,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012879188394169093,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": -0.0016406779090828594,
              "gain_rel": -0.1273898524402095,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.00836006028042745,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": -0.006657025046596082,
              "gain_rel": -0.7962891203286525,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.011503991641607026,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": -0.0017822271700452669,
              "gain_rel": -0.15492250216867354,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02703169661882012,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": -0.005585237240177836,
              "gain_rel": -0.2066180794693167,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.04312268085241755,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.022085942074876963,
              "gain_rel": -0.5121653301301832,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04060419194762204,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": 0.0049362903159763105,
              "gain_rel": 0.12157095312582378,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.02146464731949661,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": 0.01127216359574702,
              "gain_rel": 0.5251501889578392,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.027768555694071582,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": 0.013688689506812854,
              "gain_rel": 0.49295648133890185,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.029114454913768628,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": 0.016442518919054128,
              "gain_rel": 0.5647544825329439,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.5,
          "improved_groups": 9,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_RAW_A",
          "baseline_mae": 0.012174835705870746,
          "baseline_model_seed_count": 1,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.012174835705870746,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": 0.0002496792703145321,
              "gain_rel": 0.020507814343164888
            },
            "42": {
              "baseline_mae": 0.012174835705870746,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": 0.0003930680516364936,
              "gain_rel": 0.03228528590713999
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.009453893854302101,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": -0.00039107091394078274,
              "gain_rel": -0.04136612066601758
            },
            "G2": {
              "baseline_mae": 0.01489577755743939,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 0.0010338182358918084,
              "gain_rel": 0.06940344214360862
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.009453893854302101,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": -0.00040157034291201515,
              "gain_rel": -0.04247671373306947
            },
            "G1/42": {
              "baseline_mae": 0.009453893854302101,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": -0.0003805714849695486,
              "gain_rel": -0.0402555275989655
            },
            "G2/3407": {
              "baseline_mae": 0.01489577755743939,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": 0.0009009288835410793,
              "gain_rel": 0.060482165504084674
            },
            "G2/42": {
              "baseline_mae": 0.01489577755743939,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.0011667075882425375,
              "gain_rel": 0.07832471878313256
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0003213736609755137,
          "gain_rel": 0.02639655012515251,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.01659684751648576,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": 0.002635545315925844,
              "gain_rel": 0.15879794721906915,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008538412628010032,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": 0.0015749054076816807,
              "gain_rel": 0.18444943765252642,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0018052742382591207,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": -0.007520247257922135,
              "gain_rel": -4.165709064332592,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007705854221487919,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": -0.0002930381953180289,
              "gain_rel": -0.03802799623445852,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.004287625893451943,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.003514631004464328,
              "gain_rel": -0.8197149405762915,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00952829116987199,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": 0.0017323392492322393,
              "gain_rel": 0.18181006629077573,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.007032242826720939,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.003110399234497933,
              "gain_rel": 0.44230543670635436,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.021194708670973703,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": -0.00105964217020545,
              "gain_rel": -0.04999559968741807,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008395787523457503,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": -0.0001852688048947903,
              "gain_rel": -0.02206687632067349,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013071477303498905,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.008111735503918024,
              "gain_rel": 0.6205676157006919,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008176369108555459,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": 0.004871696109852647,
              "gain_rel": 0.5958263435973162,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.005509488511516422,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": 0.0018851240797919389,
              "gain_rel": 0.34215954454782604,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01006309697525525,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": -0.004454797048360616,
              "gain_rel": -0.44268648700442637,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.028048437990332697,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": -0.011127687863118425,
              "gain_rel": -0.39673110734201117,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029043073901091055,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": -0.00022004667838999847,
              "gain_rel": -0.007576562974683339,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00720154694631047,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": -0.001352019092998786,
              "gain_rel": -0.18774009293815114,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015571629105115118,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": 0.009119447346923605,
              "gain_rel": 0.5856450397940677,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.017376878175279123,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 0.0024709117654078613,
              "gain_rel": 0.14219537827704035,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.01659684751648576,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": 0.001812759954439528,
              "gain_rel": 0.10922314931428402,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008538412628010032,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.002172671346892722,
              "gain_rel": 0.2544584621929997,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0018052742382591207,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": -0.006113617807133096,
              "gain_rel": -3.3865313521720877,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007705854221487919,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": -0.0007229289674797858,
              "gain_rel": -0.09381555200770407,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.004287625893451943,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.004041548029876072,
              "gain_rel": -0.9426074313172516,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00952829116987199,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": 0.0018116007104089435,
              "gain_rel": 0.19012860523586225,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.007032242826720939,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.0030391808328494585,
              "gain_rel": 0.43217802737147465,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.021194708670973703,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": -0.0010422999072417331,
              "gain_rel": -0.049177364191335636,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008395787523457503,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": -0.00034096149758590377,
              "gain_rel": -0.04061102030432174,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.01659684751648576,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": 0.003458330677412162,
              "gain_rel": 0.20837274512385434,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.008538412628010032,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": 0.0009771394684706391,
              "gain_rel": 0.11444041311205312,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.0018052742382591207,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": -0.008926876708711177,
              "gain_rel": -4.944886776493099,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.007705854221487919,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": 0.00013685257684372884,
              "gain_rel": 0.01775955953878713,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.004287625893451943,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": -0.002987713979052585,
              "gain_rel": -0.6968224498353315,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.00952829116987199,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": 0.001653077788055535,
              "gain_rel": 0.17349152734568918,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.007032242826720939,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": 0.003181617636146408,
              "gain_rel": 0.4524328460412341,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.021194708670973703,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": -0.0010769844331691703,
              "gain_rel": -0.05081383518350067,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.008395787523457503,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": -2.957611220367508e-05,
              "gain_rel": -0.003522732337025035,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013071477303498905,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.008350756714865681,
              "gain_rel": 0.6388533232299913,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008176369108555459,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": 0.004730113245876263,
              "gain_rel": 0.578510238845118,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.005509488511516422,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": 0.0018012607284401613,
              "gain_rel": 0.326937922581199,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01006309697525525,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": -0.005008286391685084,
              "gain_rel": -0.4976883760536402,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.028048437990332697,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": -0.009500341688822921,
              "gain_rel": -0.3387119700604131,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029043073901091055,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 6.098483070820365e-05,
              "gain_rel": 0.002099806339917506,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00720154694631047,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": -0.0011252400234754165,
              "gain_rel": -0.1562497657606613,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015571629105115118,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": 0.008670757743885784,
              "gain_rel": 0.5568304822414201,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.017376878175279123,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.0025203631343901443,
              "gain_rel": 0.14504119261051676,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.013071477303498905,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": 0.007872714292970366,
              "gain_rel": 0.6022819081713923,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.008176369108555459,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": 0.005013278973829031,
              "gain_rel": 0.6131424483495144,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.005509488511516422,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": 0.0019689874311437164,
              "gain_rel": 0.357381166514453,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.01006309697525525,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -0.003901307705036149,
              "gain_rel": -0.3876845979552127,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.028048437990332697,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": -0.012755034037413921,
              "gain_rel": -0.45475024462360897,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.029043073901091055,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": -0.0005010781874882006,
              "gain_rel": -0.017252932289284182,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.00720154694631047,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": -0.0015787981625221556,
              "gain_rel": -0.21923042011564098,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.015571629105115118,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": 0.009568136949961427,
              "gain_rel": 0.6144595973467152,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.017376878175279123,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": 0.0024214603964255784,
              "gain_rel": 0.1393495639435639,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.5,
          "improved_groups": 9,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 2,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "Ridge_RAW_A",
        "baseline_mae": 0.021356059099578058,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": 0.0004586805464413604,
            "gain_rel": 0.021477770983056643
          },
          "42": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": 4.870058957660156e-05,
            "gain_rel": 0.0022804108824349416
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.021356059099578058,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": 0.000253690568008981,
            "gain_rel": 0.011879090932745792
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.018062177347778326,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": -0.0011947046817239182,
            "gain_rel": -0.06614400128624962
          },
          "G2": {
            "baseline_mae": 0.02464994085137779,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": 0.0017020858177418802,
            "gain_rel": 0.06905030028283997
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": -0.000253690568008981,
        "contrast": "QSR_FULL_A - Ridge_RAW_A",
        "deterministic_baseline_reused_across_seeds": true,
        "frozen_intervention_comparison": false,
        "gain_abs": 0.000253690568008981,
        "gain_rel": 0.011879090932745792,
        "improved_batteries": 29,
        "improved_battery_fraction": 0.5087719298245614,
        "improved_battery_fraction_by_seed": {
          "3407": 0.5263157894736842,
          "42": 0.5964912280701754
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.4827586206896552,
          "G2": 0.5357142857142857
        },
        "improved_group_fraction": 0.5,
        "improved_groups": 9,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": false
    },
    "Ridge_S_A": {
      "CI": {
        "all_arms_paired": true,
        "baseline": "Ridge_S_A",
        "candidate": "QSR_FULL_A",
        "candidate_minus_baseline_ci95": [
          -0.01984856513045943,
          -0.007681221033678318
        ],
        "gain_abs_ci95": [
          0.007681221033678318,
          0.01984856513045943
        ],
        "gain_rel_ci95": [
          0.2468974503651079,
          0.531209924935654
        ],
        "interval_unstable": false,
        "new_blind_test": false,
        "population": "all",
        "resamples": 2000,
        "sampling_unit": "protocol_pair_within_source_G",
        "scope": "G",
        "seed": 20261029,
        "seed_risks_averaged_before_resampling": true,
        "subset": "all",
        "support": [
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G1"
          },
          {
            "groups": 9,
            "interval_unstable": false,
            "source_dataset": "ISU_ILCC",
            "split": "G2"
          }
        ],
        "training_selection_uncertainty_included": false,
        "window": "full"
      },
      "checks": {
        "complete_matched_support": true,
        "full_absolute_gain_at_least_0_0005": true,
        "full_positive_at_least_3_of_4_split_seed": true,
        "full_positive_each_G": true,
        "full_relative_gain_at_least_2_percent": true,
        "near_worsening_at_most_5_percent_each_G": true,
        "protocol_group_improvement_at_least_0_60": true
      },
      "comparison": {
        "CI_is_gate": false,
        "baseline": "Ridge_S_A",
        "candidate": "QSR_FULL_A",
        "full": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_S_A",
          "baseline_mae": 0.03481081253050594,
          "baseline_model_seed_count": 1,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.03481081253050594,
              "candidate_mae": 0.020897378553136697,
              "gain_abs": 0.013913433977369244,
              "gain_rel": 0.39968713643717485
            },
            "42": {
              "baseline_mae": 0.03481081253050594,
              "candidate_mae": 0.021307358510001456,
              "gain_abs": 0.013503454020504485,
              "gain_rel": 0.387909762481727
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.03134969253901913,
              "candidate_mae": 0.019256882029502244,
              "gain_abs": 0.01209281050951689,
              "gain_rel": 0.38573936552856697
            },
            "G2": {
              "baseline_mae": 0.03827193252199274,
              "candidate_mae": 0.02294785503363591,
              "gain_abs": 0.015324077488356833,
              "gain_rel": 0.4003998878172912
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.03134969253901913,
              "candidate_mae": 0.018099099910096866,
              "gain_abs": 0.013250592628922267,
              "gain_rel": 0.4226705768303797
            },
            "G1/42": {
              "baseline_mae": 0.03134969253901913,
              "candidate_mae": 0.020414664148907618,
              "gain_abs": 0.010935028390111515,
              "gain_rel": 0.3488081542267543
            },
            "G2/3407": {
              "baseline_mae": 0.03827193252199274,
              "candidate_mae": 0.023695657196176532,
              "gain_abs": 0.01457627532581621,
              "gain_rel": 0.3808607082341619
            },
            "G2/42": {
              "baseline_mae": 0.03827193252199274,
              "candidate_mae": 0.02220005287109529,
              "gain_abs": 0.01607187965089745,
              "gain_rel": 0.41993906740042036
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.021102368531569077,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.013708443998936864,
          "gain_rel": 0.3937984494594509,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.05890644030229986,
              "batteries": 1,
              "candidate_mae": 0.03980349557904547,
              "gain_abs": 0.01910294472325439,
              "gain_rel": 0.32429297416752173,
              "points": 1653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.03876001208873497,
              "batteries": 2,
              "candidate_mae": 0.008498237511305472,
              "gain_abs": 0.030261774577429495,
              "gain_rel": 0.7807472946125483,
              "points": 773,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.03656015657475828,
              "batteries": 4,
              "candidate_mae": 0.0199004837422552,
              "gain_abs": 0.01665967283250308,
              "gain_rel": 0.4556783775922116,
              "points": 1600,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.015800592375841586,
              "batteries": 3,
              "candidate_mae": 0.01852403291255379,
              "gain_abs": -0.002723440536712203,
              "gain_rel": -0.1723631919570449,
              "points": 1473,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.009977894671917243,
              "batteries": 3,
              "candidate_mae": 0.0165438566055404,
              "gain_abs": -0.006565961933623158,
              "gain_rel": -0.6580508363255266,
              "points": 1118,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.020371645580244818,
              "batteries": 4,
              "candidate_mae": 0.016315874037983347,
              "gain_abs": 0.0040557715422614715,
              "gain_rel": 0.19908904885889592,
              "points": 850,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.023094609222402595,
              "batteries": 3,
              "candidate_mae": 0.0088099203634382,
              "gain_abs": 0.014284688858964395,
              "gain_rel": 0.6185291433772232,
              "points": 1757,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.0552477653156515,
              "batteries": 2,
              "candidate_mae": 0.030622833551157035,
              "gain_abs": 0.024624931764494467,
              "gain_rel": 0.44571815029626743,
              "points": 5252,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.023428116719321383,
              "batteries": 7,
              "candidate_mae": 0.014293203962241246,
              "gain_abs": 0.009134912757080137,
              "gain_rel": 0.3899123803470934,
              "points": 7772,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.03622438488686556,
              "batteries": 3,
              "candidate_mae": 0.012628388590604216,
              "gain_abs": 0.023595996296261343,
              "gain_rel": 0.651384319428897,
              "points": 767,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.05456578781824884,
              "batteries": 4,
              "candidate_mae": 0.012026549617165795,
              "gain_abs": 0.042539238201083046,
              "gain_rel": 0.7795954187040315,
              "points": 1513,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.03009585842448319,
              "batteries": 2,
              "candidate_mae": 0.015090001892200477,
              "gain_abs": 0.015005856532282714,
              "gain_rel": 0.498602044196066,
              "points": 1209,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02812067586946159,
              "batteries": 4,
              "candidate_mae": 0.03248154120204363,
              "gain_abs": -0.004360865332582037,
              "gain_rel": -0.1550768321794796,
              "points": 1342,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06407329901059977,
              "batteries": 2,
              "candidate_mae": 0.06016380131310771,
              "gain_abs": 0.003909497697492062,
              "gain_rel": 0.0610160200561127,
              "points": 2647,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04656347957331002,
              "batteries": 3,
              "candidate_mae": 0.034735456569407075,
              "gain_abs": 0.011828023003902947,
              "gain_rel": 0.2540193111058375,
              "points": 4456,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.04124465169986664,
              "batteries": 3,
              "candidate_mae": 0.009973613585107073,
              "gain_abs": 0.031271038114759564,
              "gain_rel": 0.7581840754121504,
              "points": 2664,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.011798975423358135,
              "batteries": 4,
              "candidate_mae": 0.014917345129883141,
              "gain_abs": -0.003118369706525006,
              "gain_rel": -0.26429156724503794,
              "points": 1445,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.03176027999174094,
              "batteries": 3,
              "candidate_mae": 0.014513997403204089,
              "gain_abs": 0.017246282588536853,
              "gain_rel": 0.5430141860531972,
              "points": 5192,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.05890644030229986,
              "batteries": 1,
              "candidate_mae": 0.05591579231295448,
              "gain_abs": 0.0029906479893453825,
              "gain_rel": 0.05076945702367657,
              "points": 1653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.03876001208873497,
              "batteries": 2,
              "candidate_mae": 0.007234473677025947,
              "gain_abs": 0.03152553841170902,
              "gain_rel": 0.8133521305291713,
              "points": 773,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.03656015657475828,
              "batteries": 4,
              "candidate_mae": 0.01724950793402524,
              "gain_abs": 0.01931064864073304,
              "gain_rel": 0.5281883462738073,
              "points": 1600,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.015800592375841586,
              "batteries": 3,
              "candidate_mae": 0.0190549661036333,
              "gain_abs": -0.0032543737277917137,
              "gain_rel": -0.2059652986661126,
              "points": 1473,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.009977894671917243,
              "batteries": 3,
              "candidate_mae": 0.017342536950234962,
              "gain_abs": -0.007364642278317719,
              "gain_rel": -0.7380958128417093,
              "points": 1118,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.020371645580244818,
              "batteries": 4,
              "candidate_mae": 0.016087789445551406,
              "gain_abs": 0.004283856134693412,
              "gain_rel": 0.21028522795662785,
              "points": 850,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.023094609222402595,
              "batteries": 3,
              "candidate_mae": 0.00926358583938527,
              "gain_abs": 0.013831023383017326,
              "gain_rel": 0.5988853610738188,
              "points": 1757,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.0552477653156515,
              "batteries": 2,
              "candidate_mae": 0.03007218605628268,
              "gain_abs": 0.02517557925936882,
              "gain_rel": 0.4556850239196311,
              "points": 5252,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.023428116719321383,
              "batteries": 7,
              "candidate_mae": 0.011511139021075251,
              "gain_abs": 0.011916977698246132,
              "gain_rel": 0.5086613593835347,
              "points": 7772,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.05890644030229986,
              "batteries": 1,
              "candidate_mae": 0.02369119884513646,
              "gain_abs": 0.0352152414571634,
              "gain_rel": 0.5978164913113669,
              "points": 1653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.03876001208873497,
              "batteries": 2,
              "candidate_mae": 0.009762001345584997,
              "gain_abs": 0.02899801074314997,
              "gain_rel": 0.7481424586959254,
              "points": 773,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.03656015657475828,
              "batteries": 4,
              "candidate_mae": 0.02255145955048516,
              "gain_abs": 0.014008697024273119,
              "gain_rel": 0.38316840891061577,
              "points": 1600,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.015800592375841586,
              "batteries": 3,
              "candidate_mae": 0.017993099721474278,
              "gain_abs": -0.0021925073456326924,
              "gain_rel": -0.13876108524797717,
              "points": 1473,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.009977894671917243,
              "batteries": 3,
              "candidate_mae": 0.01574517626084584,
              "gain_abs": -0.005767281588928598,
              "gain_rel": -0.5780058598093439,
              "points": 1118,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.020371645580244818,
              "batteries": 4,
              "candidate_mae": 0.016543958630415287,
              "gain_abs": 0.0038276869498295313,
              "gain_rel": 0.18789286976116398,
              "points": 850,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.023094609222402595,
              "batteries": 3,
              "candidate_mae": 0.008356254887491131,
              "gain_abs": 0.014738354334911464,
              "gain_rel": 0.6381729256806274,
              "points": 1757,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.0552477653156515,
              "batteries": 2,
              "candidate_mae": 0.03117348104603139,
              "gain_abs": 0.024074284269620112,
              "gain_rel": 0.43575127667290375,
              "points": 5252,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.023428116719321383,
              "batteries": 7,
              "candidate_mae": 0.01707526890340724,
              "gain_abs": 0.0063528478159141435,
              "gain_rel": 0.27116340131065214,
              "points": 7772,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.03622438488686556,
              "batteries": 3,
              "candidate_mae": 0.010736910877956479,
              "gain_abs": 0.025487474008909078,
              "gain_rel": 0.7035999117310193,
              "points": 767,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.05456578781824884,
              "batteries": 4,
              "candidate_mae": 0.009036013907308061,
              "gain_abs": 0.04552977391094078,
              "gain_rel": 0.8344014762985593,
              "points": 1513,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.03009585842448319,
              "batteries": 2,
              "candidate_mae": 0.01689378497274866,
              "gain_abs": 0.01320207345173453,
              "gain_rel": 0.4386674493721884,
              "points": 1209,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02812067586946159,
              "batteries": 4,
              "candidate_mae": 0.0323461485450893,
              "gain_abs": -0.0042254726756277075,
              "gain_rel": -0.15026213079808917,
              "points": 1342,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06407329901059977,
              "batteries": 2,
              "candidate_mae": 0.055118979698920906,
              "gain_abs": 0.008954319311678866,
              "gain_rel": 0.13975118262909383,
              "points": 2647,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04656347957331002,
              "batteries": 3,
              "candidate_mae": 0.03380301150716842,
              "gain_abs": 0.012760468066141603,
              "gain_rel": 0.27404455558462704,
              "points": 4456,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.04124465169986664,
              "batteries": 3,
              "candidate_mae": 0.009754743446464556,
              "gain_abs": 0.03148990825340208,
              "gain_rel": 0.7634907062023729,
              "points": 2664,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.011798975423358135,
              "batteries": 4,
              "candidate_mae": 0.015754824072507553,
              "gain_abs": -0.003955848649149418,
              "gain_rel": -0.33527052199109797,
              "points": 1445,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.03176027999174094,
              "batteries": 3,
              "candidate_mae": 0.016356058811693674,
              "gain_abs": 0.015404221180047268,
              "gain_rel": 0.485015282738472,
              "points": 5192,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.03622438488686556,
              "batteries": 3,
              "candidate_mae": 0.014519866303251952,
              "gain_abs": 0.021704518583613608,
              "gain_rel": 0.5991687271267746,
              "points": 767,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.05456578781824884,
              "batteries": 4,
              "candidate_mae": 0.015017085327023531,
              "gain_abs": 0.03954870249122531,
              "gain_rel": 0.7247893611095035,
              "points": 1513,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.03009585842448319,
              "batteries": 2,
              "candidate_mae": 0.013286218811652293,
              "gain_abs": 0.0168096396128309,
              "gain_rel": 0.5585366390199437,
              "points": 1209,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.02812067586946159,
              "batteries": 4,
              "candidate_mae": 0.03261693385899796,
              "gain_abs": -0.004496257989536366,
              "gain_rel": -0.15989153356087005,
              "points": 1342,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.06407329901059977,
              "batteries": 2,
              "candidate_mae": 0.06520862292729451,
              "gain_abs": -0.0011353239166947415,
              "gain_rel": -0.017719142516868416,
              "points": 2647,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.04656347957331002,
              "batteries": 3,
              "candidate_mae": 0.03566790163164573,
              "gain_abs": 0.010895577941664292,
              "gain_rel": 0.23399406662704794,
              "points": 4456,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.04124465169986664,
              "batteries": 3,
              "candidate_mae": 0.01019248372374959,
              "gain_abs": 0.031052167976117047,
              "gain_rel": 0.7528774446219278,
              "points": 2664,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.011798975423358135,
              "batteries": 4,
              "candidate_mae": 0.014079866187258728,
              "gain_abs": -0.0022808907639005928,
              "gain_rel": -0.19331261249897772,
              "points": 1445,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.03176027999174094,
              "batteries": 3,
              "candidate_mae": 0.012671935994714502,
              "gain_abs": 0.01908834399702644,
              "gain_rel": 0.6010130893679225,
              "points": 5192,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.7777777777777778,
          "improved_groups": 14,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 43483,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "full"
        },
        "individual_cell_errors_reconstructed": false,
        "issues": [],
        "near": {
          "aggregation": "equal_protocol_groups_within_split_seed_then_equal_seed_within_G_then_equal_G",
          "baseline": "Ridge_S_A",
          "baseline_mae": 0.01379226208825953,
          "baseline_model_seed_count": 1,
          "batteries": 57,
          "battery_level_improvement_not_estimated_from_group_means": true,
          "by_seed": {
            "3407": {
              "baseline_mae": 0.01379226208825953,
              "candidate_mae": 0.011925156435556214,
              "gain_abs": 0.0018671056527033159,
              "gain_rel": 0.13537341741008993
            },
            "42": {
              "baseline_mae": 0.01379226208825953,
              "candidate_mae": 0.011781767654234252,
              "gain_abs": 0.0020104944340252773,
              "gain_rel": 0.14576973821695882
            }
          },
          "by_split": {
            "G1": {
              "baseline_mae": 0.010487173669007512,
              "candidate_mae": 0.009844964768242884,
              "gain_abs": 0.0006422089007646278,
              "gain_rel": 0.06123755751871757
            },
            "G2": {
              "baseline_mae": 0.017097350507511547,
              "candidate_mae": 0.013861959321547582,
              "gain_abs": 0.0032353911859639654,
              "gain_rel": 0.18923348296231798
            }
          },
          "by_split_seed": {
            "G1/3407": {
              "baseline_mae": 0.010487173669007512,
              "candidate_mae": 0.009855464197214116,
              "gain_abs": 0.0006317094717933954,
              "gain_rel": 0.060236388919568576
            },
            "G1/42": {
              "baseline_mae": 0.010487173669007512,
              "candidate_mae": 0.00983446533927165,
              "gain_abs": 0.000652708329735862,
              "gain_rel": 0.062238726117866724
            },
            "G2/3407": {
              "baseline_mae": 0.017097350507511547,
              "candidate_mae": 0.013994848673898311,
              "gain_abs": 0.0031025018336132363,
              "gain_rel": 0.18146097152597904
            },
            "G2/42": {
              "baseline_mae": 0.017097350507511547,
              "candidate_mae": 0.013729069969196853,
              "gain_abs": 0.0033682805383146944,
              "gain_rel": 0.19700599439865696
            }
          },
          "candidate": "QSR_FULL_A",
          "candidate_mae": 0.011853462044895232,
          "candidate_model_seed_count": 2,
          "deterministic_baseline_reused_across_paired_seeds": true,
          "deterministic_candidate_reused_across_paired_seeds": false,
          "gain_abs": 0.0019388000433642975,
          "gain_rel": 0.14057157781352445,
          "group_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.011149035503104907,
              "batteries": 1,
              "candidate_mae": 0.013961302200559914,
              "gain_abs": -0.0028122666974550077,
              "gain_rel": -0.2522430479902783,
              "points": 90,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.016505520487097806,
              "batteries": 2,
              "candidate_mae": 0.006963507220328351,
              "gain_abs": 0.009542013266769456,
              "gain_rel": 0.578110413072302,
              "points": 186,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.007797549888299251,
              "batteries": 4,
              "candidate_mae": 0.009325521496181256,
              "gain_abs": -0.0015279716078820046,
              "gain_rel": -0.1959553487660052,
              "points": 338,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.0031210270794673977,
              "batteries": 3,
              "candidate_mae": 0.007998892416805948,
              "gain_abs": -0.00487786533733855,
              "gain_rel": -1.5629038816833836,
              "points": 285,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.003023718096327708,
              "batteries": 3,
              "candidate_mae": 0.007802256897916271,
              "gain_abs": -0.0047785388015885635,
              "gain_rel": -1.5803519539047233,
              "points": 276,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.009601883302995015,
              "batteries": 4,
              "candidate_mae": 0.00779595192063975,
              "gain_abs": 0.0018059313823552648,
              "gain_rel": 0.18808095509679434,
              "points": 377,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.006551460608588002,
              "batteries": 3,
              "candidate_mae": 0.003921843592223006,
              "gain_abs": 0.002629617016364996,
              "gain_rel": 0.40137874185154293,
              "points": 272,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.026970218234067044,
              "batteries": 2,
              "candidate_mae": 0.022254350841179153,
              "gain_abs": 0.004715867392887891,
              "gain_rel": 0.17485462490366915,
              "points": 184,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.009664149821120464,
              "batteries": 7,
              "candidate_mae": 0.008581056328352293,
              "gain_abs": 0.0010830934927681703,
              "gain_rel": 0.11207333421105801,
              "points": 653,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012501008805744167,
              "batteries": 3,
              "candidate_mae": 0.004959741799580881,
              "gain_abs": 0.007541267006163286,
              "gain_rel": 0.6032526753119398,
              "points": 277,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.019983813601604228,
              "batteries": 4,
              "candidate_mae": 0.003304672998702812,
              "gain_abs": 0.016679140602901415,
              "gain_rel": 0.8346325148650543,
              "points": 353,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.007166258344768767,
              "batteries": 2,
              "candidate_mae": 0.003624364431724483,
              "gain_abs": 0.0035418939130442842,
              "gain_rel": 0.49424591504293164,
              "points": 187,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.011046699427298193,
              "batteries": 4,
              "candidate_mae": 0.014517894023615866,
              "gain_abs": -0.0034711945963176727,
              "gain_rel": -0.31422911605069886,
              "points": 340,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.040858955328504226,
              "batteries": 2,
              "candidate_mae": 0.03917612585345112,
              "gain_abs": 0.0016828294750531048,
              "gain_rel": 0.0411863069313258,
              "points": 181,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.030526344426564277,
              "batteries": 3,
              "candidate_mae": 0.029263120579481054,
              "gain_abs": 0.0012632238470832238,
              "gain_rel": 0.04138143203232537,
              "points": 275,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.011242012063039012,
              "batteries": 3,
              "candidate_mae": 0.008553566039309256,
              "gain_abs": 0.0026884460237297566,
              "gain_rel": 0.239142780549819,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.004891925110695533,
              "batteries": 4,
              "candidate_mae": 0.006452181758191513,
              "gain_abs": -0.00156025664749598,
              "gain_rel": -0.3189453256519994,
              "points": 370,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.015659137459385523,
              "batteries": 3,
              "candidate_mae": 0.014905966409871262,
              "gain_abs": 0.0007531710495142611,
              "gain_rel": 0.04809786308267174,
              "points": 279,
              "seed_count": 2,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "group_seed_pairs": [
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.011149035503104907,
              "batteries": 1,
              "candidate_mae": 0.01478408756204623,
              "gain_abs": -0.0036350520589413238,
              "gain_rel": -0.32604184083268856,
              "points": 90,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.016505520487097806,
              "batteries": 2,
              "candidate_mae": 0.006365741281117309,
              "gain_abs": 0.010139779205980496,
              "gain_rel": 0.6143265348043193,
              "points": 186,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.007797549888299251,
              "batteries": 4,
              "candidate_mae": 0.007918892045392216,
              "gain_abs": -0.00012134215709296535,
              "gain_rel": -0.015561574960238142,
              "points": 338,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.0031210270794673977,
              "batteries": 3,
              "candidate_mae": 0.008428783188967705,
              "gain_abs": -0.005307756109500307,
              "gain_rel": -1.7006440426034604,
              "points": 285,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.003023718096327708,
              "batteries": 3,
              "candidate_mae": 0.008329173923328015,
              "gain_abs": -0.005305455827000307,
              "gain_rel": -1.7546132469967224,
              "points": 276,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.009601883302995015,
              "batteries": 4,
              "candidate_mae": 0.007716690459463046,
              "gain_abs": 0.001885192843531969,
              "gain_rel": 0.19633573790091166,
              "points": 377,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.006551460608588002,
              "batteries": 3,
              "candidate_mae": 0.003993061993871481,
              "gain_abs": 0.0025583986147165215,
              "gain_rel": 0.39050812751019776,
              "points": 272,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.026970218234067044,
              "batteries": 2,
              "candidate_mae": 0.022237008578215436,
              "gain_abs": 0.004733209655851608,
              "gain_rel": 0.17549764020347902,
              "points": 184,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.009664149821120464,
              "batteries": 7,
              "candidate_mae": 0.008736749021043407,
              "gain_abs": 0.0009274008000770568,
              "gain_rel": 0.09596299904729061,
              "points": 653,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "8d9e643eddd50c40",
              "baseline_mae": 0.011149035503104907,
              "batteries": 1,
              "candidate_mae": 0.013138516839073596,
              "gain_abs": -0.00198948133596869,
              "gain_rel": -0.1784442551478679,
              "points": 90,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "6089653842cb33ad",
              "baseline_mae": 0.016505520487097806,
              "batteries": 2,
              "candidate_mae": 0.007561273159539392,
              "gain_abs": 0.008944247327558413,
              "gain_rel": 0.5418942913402846,
              "points": 186,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "0c041db98381a7c7",
              "baseline_mae": 0.007797549888299251,
              "batteries": 4,
              "candidate_mae": 0.010732150946970297,
              "gain_abs": -0.0029346010586710457,
              "gain_rel": -0.3763491225717725,
              "points": 338,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ff8ec28695c942af",
              "baseline_mae": 0.0031210270794673977,
              "batteries": 3,
              "candidate_mae": 0.00756900164464419,
              "gain_abs": -0.004447974565176793,
              "gain_rel": -1.4251637207633068,
              "points": 285,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "144c14e2f43a12d4",
              "baseline_mae": 0.003023718096327708,
              "batteries": 3,
              "candidate_mae": 0.007275339872504528,
              "gain_abs": -0.00425162177617682,
              "gain_rel": -1.4060906608127246,
              "points": 276,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9b4aa30e6788cf4f",
              "baseline_mae": 0.009601883302995015,
              "batteries": 4,
              "candidate_mae": 0.007875213381816454,
              "gain_abs": 0.0017266699211785606,
              "gain_rel": 0.17982617229267706,
              "points": 377,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "949c815b110b4ccf",
              "baseline_mae": 0.006551460608588002,
              "batteries": 3,
              "candidate_mae": 0.0038506251905745313,
              "gain_abs": 0.002700835418013471,
              "gain_rel": 0.4122493561928881,
              "points": 272,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "ebdfed34c8ade219",
              "baseline_mae": 0.026970218234067044,
              "batteries": 2,
              "candidate_mae": 0.022271693104142874,
              "gain_abs": 0.004698525129924171,
              "gain_rel": 0.17421160960385912,
              "points": 184,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "a2eaae383edb7029",
              "baseline_mae": 0.009664149821120464,
              "batteries": 7,
              "candidate_mae": 0.008425363635661178,
              "gain_abs": 0.0012387861854592855,
              "gain_rel": 0.1281836693748256,
              "points": 653,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G1"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012501008805744167,
              "batteries": 3,
              "candidate_mae": 0.004720720588633222,
              "gain_abs": 0.0077802882171109445,
              "gain_rel": 0.6223728291060743,
              "points": 277,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.019983813601604228,
              "batteries": 4,
              "candidate_mae": 0.003446255862679196,
              "gain_abs": 0.016537557738925034,
              "gain_rel": 0.8275476377340438,
              "points": 353,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.007166258344768767,
              "batteries": 2,
              "candidate_mae": 0.0037082277830762607,
              "gain_abs": 0.0034580305616925067,
              "gain_rel": 0.482543385310244,
              "points": 187,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.011046699427298193,
              "batteries": 4,
              "candidate_mae": 0.015071383366940335,
              "gain_abs": -0.004024683939642141,
              "gain_rel": -0.36433361531467867,
              "points": 340,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.040858955328504226,
              "batteries": 2,
              "candidate_mae": 0.03754877967915562,
              "gain_abs": 0.003310175649348608,
              "gain_rel": 0.08101469121603672,
              "points": 181,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.030526344426564277,
              "batteries": 3,
              "candidate_mae": 0.02898208907038285,
              "gain_abs": 0.001544255356181426,
              "gain_rel": 0.05058762800427562,
              "points": 275,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.011242012063039012,
              "batteries": 3,
              "candidate_mae": 0.008326786969785886,
              "gain_abs": 0.002915225093253126,
              "gain_rel": 0.2593152432950747,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.004891925110695533,
              "batteries": 4,
              "candidate_mae": 0.006900871361229333,
              "gain_abs": -0.0020089462505338005,
              "gain_rel": -0.41066578189055086,
              "points": 370,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.015659137459385523,
              "batteries": 3,
              "candidate_mae": 0.014856515040888979,
              "gain_abs": 0.0008026224184965441,
              "gain_rel": 0.05125585113345315,
              "points": 279,
              "seed": 42,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "9e522151be815507",
              "baseline_mae": 0.012501008805744167,
              "batteries": 3,
              "candidate_mae": 0.0051987630105285385,
              "gain_abs": 0.007302245795215628,
              "gain_rel": 0.5841325215178054,
              "points": 277,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "8fb778116a603029",
              "baseline_mae": 0.019983813601604228,
              "batteries": 4,
              "candidate_mae": 0.0031630901347264283,
              "gain_abs": 0.0168207234668778,
              "gain_rel": 0.8417173919960649,
              "points": 353,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "10cfdd309e6b69e9",
              "baseline_mae": 0.007166258344768767,
              "batteries": 2,
              "candidate_mae": 0.0035405010803727056,
              "gain_abs": 0.0036257572643960618,
              "gain_rel": 0.5059484447756193,
              "points": 187,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "32f27bffd03d82cb",
              "baseline_mae": 0.011046699427298193,
              "batteries": 4,
              "candidate_mae": 0.0139644046802914,
              "gain_abs": -0.002917705252993206,
              "gain_rel": -0.2641246167867192,
              "points": 340,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "02f1133aec375dd3",
              "baseline_mae": 0.040858955328504226,
              "batteries": 2,
              "candidate_mae": 0.04080347202774662,
              "gain_abs": 5.548330075760832e-05,
              "gain_rel": 0.0013579226466150442,
              "points": 181,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "87c00b8b13bf7d2d",
              "baseline_mae": 0.030526344426564277,
              "batteries": 3,
              "candidate_mae": 0.029544152088579256,
              "gain_abs": 0.0009821923379850217,
              "gain_rel": 0.03217523606037511,
              "points": 275,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "40291a79d34869e3",
              "baseline_mae": 0.011242012063039012,
              "batteries": 3,
              "candidate_mae": 0.008780345108832625,
              "gain_abs": 0.002461666954206387,
              "gain_rel": 0.2189703178045633,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "a2896d11bf89dd37",
              "baseline_mae": 0.004891925110695533,
              "batteries": 4,
              "candidate_mae": 0.006003492155153692,
              "gain_abs": -0.0011115670444581593,
              "gain_rel": -0.22722486941344794,
              "points": 370,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            },
            {
              "anonymous_split_group_id": "f345d048509f6f33",
              "baseline_mae": 0.015659137459385523,
              "batteries": 3,
              "candidate_mae": 0.014955417778853545,
              "gain_abs": 0.0007037196805319782,
              "gain_rel": 0.04493987503189034,
              "points": 279,
              "seed": 3407,
              "source_dataset": "ISU_ILCC",
              "split": "G2"
            }
          ],
          "improved_group_fraction": 0.6666666666666666,
          "improved_groups": 12,
          "issues": [],
          "paired_training_seed_count": 2,
          "points": 5202,
          "population": "all",
          "positive_split_seed_count": 4,
          "split_seed_count": 4,
          "status": "COMPLETE",
          "tested_groups": 18,
          "window": "near"
        },
        "no_stage_route": true,
        "population": "all",
        "scope": "fixed_development_test_benchmark_not_stage_authorization",
        "source_validation_only": false,
        "status": "COMPLETE",
        "test_results_used": true
      },
      "paired": {
        "baseline": "Ridge_S_A",
        "baseline_mae": 0.03481081253050594,
        "by_seed": {
          "3407": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.020897378553136697,
            "gain_abs": 0.013913433977369244,
            "gain_rel": 0.39968713643717485
          },
          "42": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.021307358510001456,
            "gain_abs": 0.013503454020504485,
            "gain_rel": 0.387909762481727
          }
        },
        "by_source": {
          "ISU_ILCC": {
            "baseline_mae": 0.03481081253050594,
            "candidate_mae": 0.021102368531569077,
            "gain_abs": 0.013708443998936864,
            "gain_rel": 0.3937984494594509
          }
        },
        "by_split": {
          "G1": {
            "baseline_mae": 0.03134969253901913,
            "candidate_mae": 0.019256882029502244,
            "gain_abs": 0.01209281050951689,
            "gain_rel": 0.38573936552856697
          },
          "G2": {
            "baseline_mae": 0.03827193252199274,
            "candidate_mae": 0.02294785503363591,
            "gain_abs": 0.015324077488356833,
            "gain_rel": 0.4003998878172912
          }
        },
        "candidate": "QSR_FULL_A",
        "candidate_mae": 0.021102368531569077,
        "candidate_minus_baseline": -0.013708443998936864,
        "contrast": "QSR_FULL_A - Ridge_S_A",
        "deterministic_baseline_reused_across_seeds": true,
        "frozen_intervention_comparison": false,
        "gain_abs": 0.013708443998936864,
        "gain_rel": 0.3937984494594509,
        "improved_batteries": 44,
        "improved_battery_fraction": 0.7719298245614035,
        "improved_battery_fraction_by_seed": {
          "3407": 0.7192982456140351,
          "42": 0.7719298245614035
        },
        "improved_battery_fraction_by_split": {
          "G1": 0.7931034482758621,
          "G2": 0.75
        },
        "improved_group_fraction": 0.7777777777777778,
        "improved_groups": 14,
        "information_budget_match": true,
        "missing": [],
        "paired_batteries": 57,
        "points": 43483,
        "population": "all",
        "scope": "G",
        "status": "COMPLETE",
        "subset": "all",
        "tested_groups": 18,
        "window": "full"
      },
      "pass": true
    }
  },
  "scope": {
    "B_MATR_Flow_A_context_only": false,
    "all_authorized_source_selections_precede_new_test": true,
    "frozen_reference_same_split_seed_only": true,
    "historically_exposed_development": true,
    "same_V1_1_population": true
  },
  "source": "ISU_ILCC",
  "source_validation_only": false,
  "status": "COMPLETE",
  "strongest_matching_reference": "HierGRU_Flow_A",
  "strongest_reference_rule": "minimum full risk in preregistered matching comparator family; descriptive benchmark only",
  "test_results_used_for_stage_authorization": false,
  "whole_2048_state_observed": false
}
~~~

| G | 模型 | seed | 状态 | source-val全程MAE | 有效更新 | 物理计费 | best | late-best | 注册参数 | 有梯度参数 | 非零梯度参数 | 训练秒 | 训练峰VRAM字节 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | QSR_FULL_A | 42 | COMPLETE | 0.0223307702 | 400 | 400 | 250 | 否 | 170768 | 170768 | 170768 | 77.391 | 880420352 |
| G1 | QSR_FULL_A | 3407 | COMPLETE | 0.0217517996 | 475 | 475 | 325 | 否 | 170768 | 170768 | 170768 | 90.25 | 880420352 |
| G1 | QSR_PROJECTED_A | 42 | COMPLETE | 0.0224847125 | 400 | 400 | 250 | 否 | 170768 | 170768 | 170768 | 76.859 | 880420352 |
| G1 | QSR_PROJECTED_A | 3407 | COMPLETE | 0.0215119483 | 475 | 475 | 325 | 否 | 170768 | 170768 | 170768 | 95.282 | 880420352 |
| G1 | QSR_BYPASS_A | 42 | COMPLETE | 0.0226820842 | 375 | 375 | 225 | 否 | 170768 | 170768 | 170768 | 74.328 | 880420352 |
| G1 | QSR_BYPASS_A | 3407 | COMPLETE | 0.0215656884 | 475 | 475 | 325 | 否 | 170768 | 170768 | 170768 | 95.547 | 880420352 |
| G2 | QSR_FULL_A | 42 | COMPLETE | 0.0139923846 | 525 | 525 | 375 | 否 | 170768 | 170768 | 170768 | 104.188 | 880420352 |
| G2 | QSR_FULL_A | 3407 | COMPLETE | 0.0141129834 | 350 | 350 | 200 | 否 | 170768 | 170768 | 170768 | 75.954 | 880420352 |
| G2 | QSR_PROJECTED_A | 42 | COMPLETE | 0.0142341167 | 550 | 550 | 400 | 否 | 170768 | 170768 | 170768 | 120.453 | 880420352 |
| G2 | QSR_PROJECTED_A | 3407 | COMPLETE | 0.014107644 | 350 | 350 | 200 | 否 | 170768 | 170768 | 170768 | 72.688 | 880420352 |
| G2 | QSR_BYPASS_A | 42 | COMPLETE | 0.0144903964 | 325 | 325 | 175 | 否 | 170768 | 170768 | 170768 | 66.453 | 880420352 |
| G2 | QSR_BYPASS_A | 3407 | COMPLETE | 0.0141011856 | 350 | 350 | 200 | 否 | 170768 | 170768 | 170768 | 70.859 | 880420352 |

| G | 模型 | seed | 精度 | batch | 含选模/复算总秒 | 总峰VRAM字节 | 数值后端 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| G1 | QSR_FULL_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 78.094 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G1 | QSR_FULL_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 90.969 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G1 | QSR_PROJECTED_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 77.609 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G1 | QSR_PROJECTED_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 96.125 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G1 | QSR_BYPASS_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 75.047 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G1 | QSR_BYPASS_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 96.328 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_FULL_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 105.016 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_FULL_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 76.61 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_PROJECTED_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 121.359 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_PROJECTED_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 73.36 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_BYPASS_A | 42 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 67.078 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |
| G2 | QSR_BYPASS_A | 3407 | CUDA_BF16_training_scan_flow_FP32_FP32_evaluation | 32 | 71.484 | 880420352 | {"cuda_matmul_allow_tf32": false, "cudnn_allow_tf32": false, "float32_matmul_precision": "highest"} |

| G | 模型 | seed | 初值SHA256 | 选中checkpoint SHA256 | 选中验证事件 |
| --- | --- | --- | --- | --- | --- |
| G1 | QSR_FULL_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 807ce717deef2ac143e46cc18f23fe0109c648174ccd7b63e956c2400e305de6 | G1__QSR_FULL_A__seed42__validation_10 |
| G1 | QSR_FULL_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | f18af106a3715a9a746f7b251b0b964194ee4e9346bcc6aa4fb9a7854d28a720 | G1__QSR_FULL_A__seed3407__validation_13 |
| G1 | QSR_PROJECTED_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 41401640b6869a9af09a3919a0c03960ee2e2034a4b14d60b829b414f3a347fc | G1__QSR_PROJECTED_A__seed42__validation_10 |
| G1 | QSR_PROJECTED_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | 91887d532c2c38a4b02c25dcea5a18bce8ce06b36928e0d48fbde2c901477e31 | G1__QSR_PROJECTED_A__seed3407__validation_13 |
| G1 | QSR_BYPASS_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 8b733930fed4e0f501f91adb284b4e5603b9dee665889c4ec093d7214f94cae6 | G1__QSR_BYPASS_A__seed42__validation_9 |
| G1 | QSR_BYPASS_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | c0b078933f95fdf6eaf5d41942c2f859c9e4b27d07735a38e9da29bfd45ffebd | G1__QSR_BYPASS_A__seed3407__validation_13 |
| G2 | QSR_FULL_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 05243e4d392897c9447ca5028c5d2fd733e809ed9a6d1560c79f51fa630976ef | G2__QSR_FULL_A__seed42__validation_15 |
| G2 | QSR_FULL_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | 28f8d8c3b30271eafce4268da50594365fe75515d94172cbfb73c64cad30b35f | G2__QSR_FULL_A__seed3407__validation_8 |
| G2 | QSR_PROJECTED_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 1292be3e0e4025d305533c5b66c98f4c7735e356680c7189660b15901622d521 | G2__QSR_PROJECTED_A__seed42__validation_16 |
| G2 | QSR_PROJECTED_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | 8ea3f118b62fcd9ab95f16265a62a8a8a8d094f8c11b742e64b4b54b1e25f7d0 | G2__QSR_PROJECTED_A__seed3407__validation_8 |
| G2 | QSR_BYPASS_A | 42 | 889aa3ddf98744716b95e1df943bd158b24266976dfde31dadfacd7e44696999 | 440284e55b10749ccff063c393ee3bca3164c5c2bdeac80bce86a2706c600fa7 | G2__QSR_BYPASS_A__seed42__validation_7 |
| G2 | QSR_BYPASS_A | 3407 | b07070f5c8f84d7027a79e6824ee7cfcb5597a81d56ddc71b5b993cdeb182d41 | 3d9002fe0a770d0c0c1c9cbdb357a1be355027d988ad2371c8dc2c21551de76b | G2__QSR_BYPASS_A__seed3407__validation_8 |

冻结 CFIX source-validation 干预（不是训练臂，不用于准入）：

| scope | model | seed | subset | population | window | aggregation | registered_batteries | population_batteries | batteries | unsupported_batteries | points | groups | mae | rmse | bias | mse | cell_macro_mae | cell_macro_rmse | cell_macro_bias | cell_macro_mse | prediction_min_scored | prediction_max_scored | prediction_min_future | prediction_max_future | role | selection_or_gate_input | kind | status | missing_units | seed_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| G | QSR_FULL_A | 42 | all | B_joint | far | equal_G_risks | 26 | 22 | 22 | 0 | 14543 | 8 | 0.02994459646197693 | 0.03297298890362651 | 0.01714217670653283 | 0.001741381299550421 | 0.02810029690123968 | 0.030832117629556517 | 0.015013103539787593 | 0.0015230345907766981 | 0.802206847912226 | 1.0086325883865357 | 0.5473670482635498 | 1.0086325883865357 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | B_joint | far | equal_G_risks | 26 | 22 | 22 | 0 | 14543 | 8 | 0.03140906827276417 | 0.03461827932851903 | 0.02350375934821623 | 0.0019937802764789345 | 0.029184756724093402 | 0.03200973126159296 | 0.020540905898353223 | 0.001722506541687526 | 0.7916492318495726 | 1.030158593780116 | 0.5400031089782715 | 1.030158593780116 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | B_joint | far | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 14543 | 8 | 0.030676832367370552 | 0.03379563411607277 | 0.02032296802737453 | 0.0018675807880146778 | 0.02864252681266654 | 0.03142092444557474 | 0.017777004719070406 | 0.001622770566232112 | 0.7916492318495726 | 1.030158593780116 | 0.5400031089782715 | 1.030158593780116 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | B_joint | full | equal_G_risks | 26 | 22 | 22 | 0 | 22601 | 8 | 0.01751425498659099 | 0.021901397031007023 | -0.0010990578803590568 | 0.0006700110666794448 | 0.01651758534922165 | 0.020547265788965416 | -0.0012617905016395336 | 0.0005899000832604936 | 0.802206847912226 | 1.0640496969223023 | 0.5473670482635498 | 1.0640496969223023 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | B_joint | full | equal_G_risks | 26 | 22 | 22 | 0 | 22601 | 8 | 0.017098631354234808 | 0.022008266231323823 | 0.004535364262275309 | 0.0006894889337116068 | 0.01603519583110111 | 0.020419625260884276 | 0.003711105879093483 | 0.0005949438622433327 | 0.7916492318495726 | 1.0640733003616334 | 0.5400031089782715 | 1.0640733003616334 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | B_joint | full | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 22601 | 8 | 0.017306443170412897 | 0.021954831631165423 | 0.001718153190958126 | 0.0006797500001955258 | 0.01627639059016138 | 0.020483445524924846 | 0.0012246576887269748 | 0.0005924219727519132 | 0.7916492318495726 | 1.0640733003616334 | 0.5400031089782715 | 1.0640733003616334 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | B_joint | mid | equal_G_risks | 26 | 22 | 22 | 0 | 6075 | 8 | 0.01846715531377858 | 0.020756156591053114 | -0.011269381695281236 | 0.0006826721703389051 | 0.017189958918287604 | 0.019331498899666195 | -0.009789606487900547 | 0.0006116418295301366 | 0.8300958169134041 | 1.0253734441903921 | 0.8300958169134041 | 1.0253734441903921 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | B_joint | mid | equal_G_risks | 26 | 22 | 22 | 0 | 6075 | 8 | 0.015313284091527102 | 0.01821443921677296 | -0.006429440607856292 | 0.00048952537127368 | 0.014489708474438548 | 0.017126708388621875 | -0.005402128671851672 | 0.0004412717600721649 | 0.8294764176795357 | 1.0332983970642091 | 0.8294764176795357 | 1.0332983970642091 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | B_joint | mid | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 6075 | 8 | 0.01689021970265284 | 0.019485297903913037 | -0.008849411151568764 | 0.0005860987708062926 | 0.015839833696363076 | 0.018229103644144033 | -0.00759586757987611 | 0.0005264567948011508 | 0.8294764176795357 | 1.0332983970642091 | 0.8294764176795357 | 1.0332983970642091 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | B_joint | near | equal_G_risks | 26 | 22 | 22 | 0 | 1983 | 8 | 0.013419707037927707 | 0.015918429908360367 | -0.010044222456781916 | 0.0005481991092599376 | 0.012107850969395869 | 0.014233793524620671 | -0.008429074500271338 | 0.00046765019775328695 | 0.9080981340163794 | 1.0640496969223023 | 0.9080981340163794 | 1.0640496969223023 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | B_joint | near | equal_G_risks | 26 | 22 | 22 | 0 | 1983 | 8 | 0.01266476267668827 | 0.014987014456978446 | -0.008679955156228894 | 0.0004779963076489955 | 0.011467476099375602 | 0.01345750415007007 | -0.007162895456111846 | 0.0004079699278566439 | 0.9081868651585702 | 1.0640733003616334 | 0.9081868651585702 | 1.0640733003616334 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | B_joint | near | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 1983 | 8 | 0.013042234857307988 | 0.015452722182669406 | -0.009362088806505405 | 0.0005130977084544665 | 0.011787663534385736 | 0.01384564883734537 | -0.0077959849781915926 | 0.0004378100628049654 | 0.9080981340163794 | 1.0640733003616334 | 0.9080981340163794 | 1.0640733003616334 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | all | far | equal_G_risks | 26 | 26 | 22 | 4 | 14543 | 8 | 0.02994459646197693 | 0.03297298890362651 | 0.01714217670653283 | 0.001741381299550421 | 0.02810029690123968 | 0.030832117629556517 | 0.015013103539787593 | 0.0015230345907766981 | 0.802206847912226 | 1.0086325883865357 | 0.5473670482635498 | 1.0086325883865357 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | all | far | equal_G_risks | 26 | 26 | 22 | 4 | 14543 | 8 | 0.03140906827276417 | 0.03461827932851903 | 0.02350375934821623 | 0.0019937802764789345 | 0.029184756724093402 | 0.03200973126159296 | 0.020540905898353223 | 0.001722506541687526 | 0.7916492318495726 | 1.030158593780116 | 0.5387011528015138 | 1.030158593780116 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | all | far | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 22 | 4 | 14543 | 8 | 0.030676832367370552 | 0.03379563411607277 | 0.02032296802737453 | 0.0018675807880146778 | 0.02864252681266654 | 0.03142092444557474 | 0.017777004719070406 | 0.001622770566232112 | 0.7916492318495726 | 1.030158593780116 | 0.5387011528015138 | 1.030158593780116 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | all | full | equal_G_risks | 26 | 26 | 26 | 0 | 23766 | 8 | 0.018161577353501636 | 0.02290965401786197 | 0.0012332129151598108 | 0.0007621278752511223 | 0.017973338332023733 | 0.022868482188061937 | 0.001325641031192006 | 0.0007362753218852975 | 0.802206847912226 | 1.0671770768287856 | 0.5473670482635498 | 1.0676825046539307 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | all | full | equal_G_risks | 26 | 26 | 26 | 0 | 23766 | 8 | 0.017932391514170674 | 0.023152646623982545 | 0.006449452489374555 | 0.000800941921178399 | 0.01773719160410603 | 0.02314382241110327 | 0.00610358828442456 | 0.0007781167954217171 | 0.7916492318495726 | 1.0672240452888686 | 0.5387011528015138 | 1.067705821990967 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | all | full | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 23766 | 8 | 0.018046984433836157 | 0.023031150320922258 | 0.003841332702267183 | 0.0007815348982147606 | 0.01785526496806488 | 0.023006152299582604 | 0.0037146146578082833 | 0.0007571960586535073 | 0.7916492318495726 | 1.0672240452888686 | 0.5387011528015138 | 1.067705821990967 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | all | mid | equal_G_risks | 26 | 26 | 26 | 0 | 6884 | 8 | 0.020601883821884034 | 0.02337343126713543 | -0.005333662325227761 | 0.0009480558984981363 | 0.020093932540870964 | 0.023093168805122195 | -0.004504590443937758 | 0.000896066699032735 | 0.8300958169134041 | 1.0253734441903921 | 0.8300958169134041 | 1.0253734441903921 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | all | mid | equal_G_risks | 26 | 26 | 26 | 0 | 6884 | 8 | 0.018293267026228563 | 0.0216388997327708 | -0.0007037529592124707 | 0.0008388995489108389 | 0.0180738098664987 | 0.021692437095658587 | -6.370731445163669e-05 | 0.0008108340272634754 | 0.8294764176795357 | 1.0332983970642091 | 0.8294764176795357 | 1.0332983970642091 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | all | mid | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 6884 | 8 | 0.0194475754240563 | 0.022506165499953115 | -0.003018707642220116 | 0.0008934777237044876 | 0.01908387120368483 | 0.02239280295039039 | -0.0022841488791946977 | 0.0008534503631481052 | 0.8294764176795357 | 1.0332983970642091 | 0.8294764176795357 | 1.0332983970642091 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_A | 42 | all | all | near | equal_G_risks | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012678726636987905 | 0.014905035266438927 | -0.007841825183204119 | 0.000485702405909369 | 0.011715028686329728 | 0.013770819325760419 | -0.00709680695995883 | 0.0004240882167608049 | 0.907651972770691 | 1.0671770768287856 | 0.907651972770691 | 1.0676825046539307 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | 3407 | all | all | near | equal_G_risks | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012095395676694121 | 0.014202251973492518 | -0.006504306759691935 | 0.00043059573458049326 | 0.011154442815405206 | 0.013089396791076721 | -0.005816734884317521 | 0.00037561806196951815 | 0.9077072381973267 | 1.0672240452888686 | 0.9077072381973267 | 1.067705821990967 | source_validation | False | trained_parent | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_A | mean | all | all | near | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012387061156841014 | 0.014553643619965723 | -0.007173065971448027 | 0.0004581490702449311 | 0.011434735750867467 | 0.01343010805841857 | -0.006456770922138175 | 0.00039985313936516154 | 0.907651972770691 | 1.0672240452888686 | 0.907651972770691 | 1.067705821990967 | source_validation | False | trained_parent | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | B_joint | far | equal_G_risks | 26 | 22 | 22 | 0 | 14543 | 8 | 0.03308705882149297 | 0.03642616674275109 | 0.02377310713240632 | 0.002037687264108432 | 0.03108969042812393 | 0.03411704657016025 | 0.021803999379916256 | 0.0017862710577937423 | 0.8096131890248031 | 1.0087332650234826 | 0.5884287357330322 | 1.0087332650234826 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | B_joint | far | equal_G_risks | 26 | 22 | 22 | 0 | 14543 | 8 | 0.040620374374963 | 0.04432345826305553 | 0.03709494062546316 | 0.00293026832311791 | 0.0379336736583354 | 0.041254133599370135 | 0.03433844364799125 | 0.0025692185426403015 | 0.8112553086036292 | 1.029388275899385 | 0.5901618480682373 | 1.029388275899385 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | B_joint | far | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 14543 | 8 | 0.03685371659822799 | 0.04037481250290331 | 0.030434023878934742 | 0.002483977793613171 | 0.034511682043229665 | 0.03768559008476519 | 0.02807122151395375 | 0.0021777448002170217 | 0.8096131890248031 | 1.029388275899385 | 0.5884287357330322 | 1.029388275899385 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | B_joint | full | equal_G_risks | 26 | 22 | 22 | 0 | 22601 | 8 | 0.0183463784038969 | 0.023477202356135367 | 0.002606136346527178 | 0.0007455560299411714 | 0.017302523178443413 | 0.022053680660253185 | 0.002566935533530984 | 0.000654126845483943 | 0.8096131890248031 | 1.0640368223190309 | 0.5884287357330322 | 1.0640368223190309 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | B_joint | full | equal_G_risks | 26 | 22 | 22 | 0 | 22601 | 8 | 0.02061774558769471 | 0.027314599570409815 | 0.013156823086717447 | 0.0009709358336300873 | 0.01945417232526089 | 0.025504706284058803 | 0.01253887887671724 | 0.0008508723290056063 | 0.8112553086036292 | 1.0641108512878419 | 0.5901618480682373 | 1.0641108512878419 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | B_joint | full | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 22601 | 8 | 0.019482061995795802 | 0.025395900963272593 | 0.007881479716622312 | 0.0008582459317856293 | 0.018378347751852153 | 0.023779193472155992 | 0.007552907205124112 | 0.0007524995872447747 | 0.8096131890248031 | 1.0641108512878419 | 0.5884287357330322 | 1.0641108512878419 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | B_joint | mid | equal_G_risks | 26 | 22 | 22 | 0 | 6075 | 8 | 0.018611308800169927 | 0.021091661549724652 | -0.010044222903325762 | 0.0007037465642134199 | 0.01730224588298285 | 0.01961365311243282 | -0.008531294227647063 | 0.0006287206916630611 | 0.8342886014988549 | 1.0249013044895272 | 0.8342886014988549 | 1.0249013044895272 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | B_joint | mid | equal_G_risks | 26 | 22 | 22 | 0 | 6075 | 8 | 0.01708431397269837 | 0.02068681177296948 | -0.000799012467377477 | 0.0005940261148625825 | 0.016218192003249258 | 0.019440896425104937 | 0.00034699579886819047 | 0.0005371246927091365 | 0.8426182147703674 | 1.0321003198623657 | 0.8426182147703674 | 1.0321003198623657 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | B_joint | mid | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 6075 | 8 | 0.017847811386434147 | 0.020889236661347066 | -0.005421617685351619 | 0.0006488863395380012 | 0.016760218943116054 | 0.01952727476876888 | -0.0040921492143894365 | 0.0005829226921860988 | 0.8342886014988549 | 1.0321003198623657 | 0.8342886014988549 | 1.0321003198623657 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | B_joint | near | equal_G_risks | 26 | 22 | 22 | 0 | 1983 | 8 | 0.013484461468861848 | 0.015998440121016234 | -0.010272522155389789 | 0.0005544158573981493 | 0.012153084869429627 | 0.014292277593229263 | -0.008652092796606978 | 0.0004727523679004026 | 0.9077298723734343 | 1.0640368223190309 | 0.9077298723734343 | 1.0640368223190309 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | B_joint | near | equal_G_risks | 26 | 22 | 22 | 0 | 1983 | 8 | 0.012666913013293611 | 0.01494485904888129 | -0.007706178615653686 | 0.000485172108675111 | 0.011527828970489115 | 0.013473416032314793 | -0.006158562873926818 | 0.00041445691641059027 | 0.9112415542969338 | 1.0641108512878419 | 0.9112415542969338 | 1.0641108512878419 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | B_joint | near | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 22 | 22 | 0 | 1983 | 8 | 0.01307568724107773 | 0.015471649584948762 | -0.008989350385521738 | 0.0005197939830366301 | 0.011840456919959372 | 0.013882846812772028 | -0.007405327835266899 | 0.0004436046421554964 | 0.9077298723734343 | 1.0641108512878419 | 0.9077298723734343 | 1.0641108512878419 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | all | far | equal_G_risks | 26 | 26 | 22 | 4 | 14543 | 8 | 0.03308705882149297 | 0.03642616674275109 | 0.02377310713240632 | 0.002037687264108432 | 0.03108969042812393 | 0.03411704657016025 | 0.021803999379916256 | 0.0017862710577937423 | 0.8096131890248031 | 1.0087332650234826 | 0.5884287357330322 | 1.0087332650234826 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | all | far | equal_G_risks | 26 | 26 | 22 | 4 | 14543 | 8 | 0.040620374374963 | 0.04432345826305553 | 0.03709494062546316 | 0.00293026832311791 | 0.0379336736583354 | 0.041254133599370135 | 0.03433844364799125 | 0.0025692185426403015 | 0.8112553086036292 | 1.029388275899385 | 0.5901618480682373 | 1.029388275899385 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | all | far | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 22 | 4 | 14543 | 8 | 0.03685371659822799 | 0.04037481250290331 | 0.030434023878934742 | 0.002483977793613171 | 0.034511682043229665 | 0.03768559008476519 | 0.02807122151395375 | 0.0021777448002170217 | 0.8096131890248031 | 1.029388275899385 | 0.5884287357330322 | 1.029388275899385 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | all | full | equal_G_risks | 26 | 26 | 26 | 0 | 23766 | 8 | 0.018876480058258913 | 0.024302649445693034 | 0.004700343574410563 | 0.0008227959205346547 | 0.018732488678156276 | 0.024342519504876692 | 0.004755406644001186 | 0.0008005387400072685 | 0.8096131890248031 | 1.0671562365996532 | 0.5884287357330322 | 1.0676695823669435 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | all | full | equal_G_risks | 26 | 26 | 26 | 0 | 23766 | 8 | 0.02122102075096221 | 0.028098332761223435 | 0.014691747727133386 | 0.0010541868543434121 | 0.020893634463406235 | 0.028136725534309938 | 0.014483925320964552 | 0.0010362281293352172 | 0.8112553086036292 | 1.0673013809399727 | 0.5901618480682373 | 1.0677435874938965 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | all | full | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 23766 | 8 | 0.02004875040461056 | 0.026200491103458234 | 0.009696045650771975 | 0.0009384913874390334 | 0.019813061570781255 | 0.026239622519593317 | 0.009619665982482869 | 0.0009183834346712428 | 0.8096131890248031 | 1.0673013809399727 | 0.5884287357330322 | 1.0677435874938965 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | all | mid | equal_G_risks | 26 | 26 | 26 | 0 | 6884 | 8 | 0.020775431206437194 | 0.023748708413984035 | -0.004149894873610662 | 0.0009693463109236403 | 0.02030798334655301 | 0.023557631325018626 | -0.0031858886170403862 | 0.0009227155215649862 | 0.8342886014988549 | 1.0249013044895272 | 0.8342886014988549 | 1.0249013044895272 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | all | mid | equal_G_risks | 26 | 26 | 26 | 0 | 6884 | 8 | 0.020175874844028947 | 0.024203820859024103 | 0.00487544416379634 | 0.0009547227039432926 | 0.01996090955443202 | 0.024468029271001914 | 0.005943992710117221 | 0.0009471583271611447 | 0.8426182147703674 | 1.0321003198623657 | 0.8426182147703674 | 1.0321003198623657 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | all | mid | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 6884 | 8 | 0.02047565302523307 | 0.02397626463650407 | 0.0003627746450928391 | 0.0009620345074334664 | 0.020134446450492515 | 0.024012830298010268 | 0.0013790520465384172 | 0.0009349369243630654 | 0.8342886014988549 | 1.0321003198623657 | 0.8342886014988549 | 1.0321003198623657 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |
| G | QSR_FULL_CFIX_A | 42 | all | all | near | equal_G_risks | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012723545986561991 | 0.014960783671775375 | -0.00807063253970177 | 0.0004903675238027173 | 0.011756712818450926 | 0.013823149068672404 | -0.007313873726002741 | 0.0004282135978890828 | 0.9076453685760498 | 1.0671562365996532 | 0.9076453685760498 | 1.0676695823669435 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | 3407 | all | all | near | equal_G_risks | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012042974539343627 | 0.01409601105203754 | -0.0055232712796647555 | 0.0004354109562583317 | 0.011018081130246797 | 0.01288361667418176 | -0.004737887425951295 | 0.00037809951224044517 | 0.9076959848403932 | 1.0673013809399727 | 0.9076959848403932 | 1.0677435874938965 | source_validation | False | frozen_intervention | 不可估 | 不可估 | 不可估 |
| G | QSR_FULL_CFIX_A | mean | all | all | near | equal_G_then_seed_risks_no_prediction_ensemble | 26 | 26 | 26 | 0 | 2339 | 8 | 0.012383260262952809 | 0.014528397361906458 | -0.0067969519096832635 | 0.0004628892400305245 | 0.011387396974348861 | 0.013353382871427082 | -0.006025880575977018 | 0.000403156555064764 | 0.9076453685760498 | 1.0673013809399727 | 0.9076453685760498 | 1.0677435874938965 | source_validation | False | frozen_intervention | COMPLETE | [] | 2 |

该文件仅描述同 selected 权重的敏感性；关掉 U 会改变活跃路径，不能等同于训练后的 PROJECTED/BYPASS 或固定C新模型。

### P2：NOT_TESTED_GATED

未生成该阶段新模型结果，不作来源负结果或跨来源成功判断。

### P3：NOT_TESTED_GATED

未生成该阶段新模型结果，不作来源负结果或跨来源成功判断。

## 工程证据、成本与尚未排除的解释

本轮合成验收实际记录（不借用上一轮测试数）：

~~~json
{
  "code_sha256": {
    "scripts/battery_mamba_prefix_future/__init__.py": "3169bad2d73cebc8b0c25af30a5f02b230b61093dd51b89d726fa8c8cc756753",
    "scripts/battery_mamba_prefix_future/baselines.py": "9b99c08b4dd019ed2abdbda01bafa8cc00e33c1908266407346cb3b2b4b092bc",
    "scripts/battery_mamba_prefix_future/common.py": "6146c40baa0d7ff05c293378f502e0c87bbf160c63b9a691f76045cca3ed78e3",
    "scripts/battery_mamba_prefix_future/data.py": "66d536830e3444be10428adcc5b6a7307cf6ab063115961818b18a4f21827d2f",
    "scripts/battery_mamba_prefix_future/decision.py": "9a403f8b2c0de2a0ce746ef7c37393d8d8b86ec492ff246b78b112068d741ad5",
    "scripts/battery_mamba_prefix_future/driver.py": "8a81ee665ae0f33e83f68cfe03288501260a7ee9c3c18986bf34dd192230cf93",
    "scripts/battery_mamba_prefix_future/model.py": "fff80bfcb114911862d29ee3bc430ae2b9845552682d17f9f54ab661596aa64c",
    "scripts/battery_mamba_prefix_future/publication.py": "dd2f4152f163edaa9b832fec800f9c4102de5aec90b0132765576ce64422d764",
    "scripts/battery_mamba_prefix_future/readout.py": "2dcee0758020b20e54663e8204a535623569968f7368a7edccdc7745e189d0f6",
    "scripts/battery_mamba_prefix_future/report.py": "796f140ccc88832610d6a207fe5937294c44b9aeb1aa88a4408c6ca000ed191a",
    "scripts/battery_mamba_prefix_future/train.py": "b48184b2f3456cbbd150832a7ba70f7d2b98408e69c47755de2a1e38578a2490",
    "scripts/causal_delta_bridge/common.py": "f7abe3a1b2bc0708b7df77a7a74662198a39cb56986f872b3efe03cfb84eab70",
    "scripts/causal_delta_bridge/legacy_c_primitives.py": "da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817",
    "scripts/causal_delta_bridge/metrics.py": "8778eda1114981f05a4dc9b25f3995bf5f6434b35cc673f7e7c6021abeecd236",
    "scripts/causal_delta_bridge/prefix.py": "4ec1ddbea049db745b3f1b724d4e5234fbf51f0f9594867b53bfe875551ec99f",
    "scripts/causal_delta_bridge/ridge.py": "d40fc3906978fb44ba2d789585bd976cff863540eb16e71e185d9aeb01bf34b4",
    "scripts/condition_generalization/__init__.py": "92b056eb296f6aa928b78ec5d4f0edac9d19b02fc4a1328410354ea9a3f8411c",
    "scripts/condition_generalization/common.py": "d17984e0e7268e07a9a664968158b8e7a34cfb32f7dd91e3bf91a4adb49f3821",
    "scripts/condition_generalization/data.py": "12ebe8e9890337f5ba150ca1df98654df3531760f3775fbbb677a849496a388e",
    "scripts/condition_generalization/decision.py": "1f6e2d1e25a4ce19e326bb9084a6b0e86d4e659790d61d9cf28ea30efb79d590",
    "scripts/condition_generalization/driver.py": "b83105ed0eb30a795abf4612da9a83b9254bba601d6b721c26cf746eea830cc7",
    "scripts/condition_generalization/metadata.py": "2182407bff0353e7b3e397deab94c44fbb2767f9c5c00278c114430daa6b778b",
    "scripts/condition_generalization/metrics.py": "1bca6ce4175c5af941f11d4d32cfe28b79fdcdb8cfde3d3b541d4e7a0a75ee6f",
    "scripts/condition_generalization/publication.py": "fb53407688fe84d8c8c542eaf6437557405426e6f4ec1f3f12bcc0d0857da4d2",
    "scripts/condition_generalization/readout.py": "64d36fd57785b1234636e74adfa1d5735980facc4a65bc7c65ba9d46627222a9",
    "scripts/condition_generalization/report.py": "0d05ec5416d0004b75a5b16cc5b37afb676600c1305f4c163a06a49c9a789ea1",
    "scripts/condition_generalization/ridge.py": "8004668ab14a9e9a7e10bcb466ae59022c66c7b376d08dbb10c8498549cb9233",
    "scripts/condition_generalization/splits.py": "4328caac22e2e49c09357635457537966fb1cd8ffb93480e8f6493f78a1d5c46",
    "scripts/condition_generalization/train.py": "4e4f138bfa3f827f9dfda4d4b07d1418c97086d03d8c52922f47985a095d817b",
    "scripts/mamba_flow_v2/__init__.py": "ecbf7444408da2786ad5f25c1f0d38e2d054772fd5feb334fa7fb02b8ed850d6",
    "scripts/mamba_flow_v2/common.py": "f446eda0fdf248afdbe859a2a0441dd12e41051122e90a2196e47ca4960f191a",
    "scripts/mamba_flow_v2/data.py": "45790c2f46ad7aad6f307775d77e68cd6c147c09d20d2972cbdc65c2130e6191",
    "scripts/mamba_flow_v2/decision.py": "639ed269b1919ccebb28b77b0cce971ddd252788aab0b40972523a29a76df9ce",
    "scripts/mamba_flow_v2/driver.py": "1f79a0ce151f841cde56d2ff1b44bdbd37222c0cb3905cdf3843e9ac34cf8d87",
    "scripts/mamba_flow_v2/model.py": "303085ebd2b6608ccca2aab72b5b3ebc66cfb10547a1d76d38037834ed5f47d5",
    "scripts/mamba_flow_v2/p0.py": "a2a8a9451453c9f7fa2c0bdaa94d1a077c9625b23cbdfc3983d7025bb4263d69",
    "scripts/mamba_flow_v2/publication.py": "1a01840bc57b29ea9ce830f8ac1d17bc64d3b2b4008b9ce4d6a23103bef77019",
    "scripts/mamba_flow_v2/readout.py": "d691a5c62add849451c0ef6c7345d5ac594b23ca6449fb594112cc2e3d3d05ba",
    "scripts/mamba_flow_v2/report.py": "28315498affe12c052bf25129b7763fd108b8cab39b91b26d907fd61c5c8ae79",
    "scripts/mamba_flow_v2/train.py": "0c1712c7943661e3a71b793a5c52b38e23a7afce4fb2387a013766f193b21cb0",
    "scripts/mamba_query_observability/__init__.py": "723063e305411f9810be68c71f54c2f3acfc5754638fb31f0d6315366195b064",
    "scripts/mamba_query_observability/common.py": "e6556cd75293d07aa0ece439c22eda2f8bc017ac511f5f6512f21b54d347fc80",
    "scripts/mamba_query_observability/data.py": "4a4eeb4e0e07e908e358bdb5ba8ccb1f7514f6c297097c8cbd28eaf67a13e56e",
    "scripts/mamba_query_observability/decision.py": "4e6700fb7cbd24669a661fbe510a213223cc894e022d807e251d9cba83b7ed35",
    "scripts/mamba_query_observability/driver.py": "12931758f4081ed9cc42a818a789ded947b504cd7c8ce879e952a85851762389",
    "scripts/mamba_query_observability/engineering.py": "876cc03d0b300aa9ba63ee69593f3db67e9041684cb766e3e2e97936bee4948d",
    "scripts/mamba_query_observability/gates.py": "fc3cfc4de00cfab40b96d7aa2fd0b4c6115d675b7cce58ad84b9029eb056e64a",
    "scripts/mamba_query_observability/model.py": "0009c6c967fe0faddb9242050d500bcbd23189905edbaed7c3425e2941147ef4",
    "scripts/mamba_query_observability/publication.py": "202b6e3cf16d751a86c9eeb69f1cde2b342195ec1bce7bcc1bcaec0141e28e54",
    "scripts/mamba_query_observability/readout.py": "e7fc06fa630119e0532585dc8d9c17e62703e1e73f828f550490b82d21e4e7c7",
    "scripts/mamba_query_observability/references.py": "54aae6766e597591f6d96d41300dff22b181a8bc7dc5717e5c64b6c32a50b74b",
    "scripts/mamba_query_observability/report.py": "7c2436763b11e3bad0292f28463ccb17d0970c6fbf2f552960cfb80003a6d118",
    "scripts/mamba_query_observability/train.py": "6f1478cfde000485d09daec57987ff9e269c9feef3706c0d02c64102e550ff5a",
    "scripts/raw_signal_strong_baseline/__init__.py": "5187bf97f67c325f7cfc364a5d001dc51ea426594cb8438f523ab590c490e5fc",
    "scripts/raw_signal_strong_baseline/common.py": "6d466c44db9c1978460a517d9b7204ac96e85e7d36c8f1c47b9debd3906990bb",
    "scripts/raw_signal_strong_baseline/data.py": "4c97280d8db2b248e6a849a797cc7e9e80e520c535863352314afbb973dbf576",
    "scripts/raw_signal_strong_baseline/decision.py": "edb250905a5e2e6f81713934bf25a4a72753ad373c53e3825c2e5cd4ebaf2342",
    "scripts/raw_signal_strong_baseline/driver.py": "97a57a48d239fc7bac8a98c62e8d811d32c2e5388b872b4ce8b51c51cc16e99a",
    "scripts/raw_signal_strong_baseline/error_decomposition.py": "47707c0290e57c7ca7dee1a2bf582bf7f23822a408747e8e3e23538d621a318a",
    "scripts/raw_signal_strong_baseline/features.py": "31de2dc6568c6aa37955e65466a10109b44522a2842153e435cf2697d6d00247",
    "scripts/raw_signal_strong_baseline/model.py": "d21f39648f0416d2328a7b2f3da819c589e6bb548c4444381d728aac098ac838",
    "scripts/raw_signal_strong_baseline/publication.py": "b02d5c4847bb8ae5326f47034519d8174a8fc483cd77495a1043827d1e62836d",
    "scripts/raw_signal_strong_baseline/readout.py": "0419e3ec2685f51e8bbb795df3c43f260b11567b3c3e2e814fc85e0b49745c5e",
    "scripts/raw_signal_strong_baseline/report.py": "76a42781bbc4a3e498389396d79930be237c02bd929d8e2e7a96e882319f006a",
    "scripts/raw_signal_strong_baseline/ridge.py": "fe2731ef37446cfa3bd6dfb18cfb977e751a89906bdbd43cbd5029a5d5ead30c",
    "scripts/raw_signal_strong_baseline/train.py": "be0d95e3b081554418f24f42f91902bf15085a4de1974e0123b368cc618dcde1",
    "scripts/regularized_nonlinear_matr/__init__.py": "656e40026e6ac68f7a01b14eec9a8854d7b18566beb927193ac13ceda13408b1",
    "scripts/regularized_nonlinear_matr/common.py": "e3326269c0a8a0557a4b043118ea160bd9589b29c884b19435efbfcf2b8d004b",
    "scripts/regularized_nonlinear_matr/data.py": "f1e03d8ff439f06cb8b8aaf802ad173a8446f49094253bbab2cc8d8fede95aaa",
    "scripts/regularized_nonlinear_matr/decision.py": "4cc20a2f96d7be4601d90de1f4c911b3f959a810a93cd35add74746ef2f21d7b",
    "scripts/regularized_nonlinear_matr/driver.py": "8aba53ac200fee690cb5b87f2685c28faebc2b77ba737a841319149113eacf79",
    "scripts/regularized_nonlinear_matr/equivalence.py": "5345e3c12713ed2f69c3f6973189e08b82bd2e14e0cc42a82505158eaef47b40",
    "scripts/regularized_nonlinear_matr/kernel.py": "c32eb2f3b7c038a77089e88491f1cb129864c3ef46f18c382781bb32e77befa9",
    "scripts/regularized_nonlinear_matr/matr.py": "58bfd2a252f955e358531dc5212824269790bf2b52e144f9840070b4c022549c",
    "scripts/regularized_nonlinear_matr/publication.py": "3a3eb0b04833da25945964213b21418c306be46b8f768cf1fa108e870872c642",
    "scripts/regularized_nonlinear_matr/readout.py": "ef3fc0d4b171038c18a26c25cd27f634127e5074b8018873c6c2d8c1de003278",
    "scripts/regularized_nonlinear_matr/report.py": "f1379e0ecb8e4cd898328ee3e51c124ff9a028a23f523c4d9cbe83e140fcc27d",
    "scripts/run_battery_mamba_prefix_future.py": "3f6c97da86414d7dec1ba373c47a23402128b5f853b3e87fb4ca26ec46b1332e",
    "scripts/run_condition_generalization.py": "103dfb4c51b75766a667cb20757afd799013b98b3dbd926f7c9896ec253bab16",
    "scripts/run_mamba_flow_v2.py": "0bc5c11b0c4939e66eae85f837d9007b76810855044ec17fbf09f012ca06030b",
    "scripts/run_mamba_query_observability.py": "974af5aa58e6bac25be56f815f746cf91ea5e227f22db694ca22bf473f6d35da",
    "scripts/run_raw_signal_strong_baseline.py": "129ab01e9fbc809fa3b2b63711cabfa41699b01dae82cf7d5e80acf53649b4f7",
    "scripts/run_regularized_nonlinear_matr.py": "e1f6a5d6af9b6391b544ea78725e8657d9460ab0cc71cb10808bf4ec19110f86",
    "scripts/run_train_zero_column_repair.py": "652ec86935c3acbdfc478c9c8b8f25f8e62dd0a4c6a234339a0381212ad40c85",
    "scripts/train_zero_column_repair/__init__.py": "8c01dff812092256ab8ffb76dedb09c3f1b249fce654096399b1a7727244ceb2",
    "scripts/train_zero_column_repair/common.py": "369a246434c87a6edbc77a70aa249254a63ac684a5692c367ee23cf2321498c9",
    "scripts/train_zero_column_repair/data.py": "dbcf84f77b87054d70687101e464e50d615e76118b261f42b5f3af0cdce351a5",
    "scripts/train_zero_column_repair/decision.py": "58730947e702db62d6df0c33165f5e471e8fc2fd9b3b03e7b8d85edef6e2e216",
    "scripts/train_zero_column_repair/driver.py": "04055db04b4b42a15c5faee16c5e8d62eaf92163c367ee657f5af8873ec362e9",
    "scripts/train_zero_column_repair/guard.py": "74f1e304a3983879e54a8562b412fd3909e0f850f0c334e1c652bbde4c382c41",
    "scripts/train_zero_column_repair/intervention.py": "969cd2737822fbaad07d003e53d6bab146697d4cdacb537e5343fc0033fd79a8",
    "scripts/train_zero_column_repair/model.py": "952a968e7725bb28900b8d2c6af7572acc35df7c3e94537aea9fa3016bed15fc",
    "scripts/train_zero_column_repair/publication.py": "377b5b5a0e43ab014aa15a34b5da72060b2c9301ee26a5556645c0ec5a9c44b7",
    "scripts/train_zero_column_repair/readout.py": "9ef3611672dda458ef793952ebf9abc2e8cfd19934766fc429df66c1c4a0a367",
    "scripts/train_zero_column_repair/report.py": "e22c990270eaba31f65e690be97557d3f70f87f0114e3b2f37b5e179a2011036",
    "scripts/train_zero_column_repair/ridge.py": "7d8ce2b989c0a080a3234ea52290dd3c5c49aff352a89fad992f85c1e53dfc16",
    "scripts/train_zero_column_repair/train.py": "3e0a4db0fb8cff1bdef48e3df015c1c7c2ae41f1581e77cc82173ade398a8a10",
    "scripts/valid_support_horizon/train.py": "3215efdf7ed5a7424dc3465f608c049a05bcf82513c92fe6358282a7a5c3dd60",
    "src/models/battery_mamba_prefix_future/__init__.py": "5e26b872b94a489f6fa0a7d4eb1b519ccf8f3dd80a9327f45a0b12cd99d17af7",
    "src/models/battery_mamba_prefix_future/model.py": "1ac751e937580af39ba610d7283a1832005b3e204d2a997231dc49546633b158",
    "src/models/causal_delta_bridge/model.py": "308335fb0fbac806ef307ccfe0ff7d4baafd3aa0f60fccaf341bc3e09b6125cd",
    "src/models/condition_generalization/__init__.py": "063ff517fe98b67e0156a38ec624ac599a38b8ffb4526f397d90578606a24cf1",
    "src/models/condition_generalization/model.py": "992e5241593956d63e2919b7cdb7f51a1d83c83592d4cf0a18015ec601982308",
    "src/models/mamba_flow_v2/__init__.py": "e73e0c1c491a657e2750aef211432e3fc0267260a9823fa9a221001bb7372823",
    "src/models/mamba_flow_v2/model.py": "7f78265126624633e1428740414553772322f5c449b22a43fb1cca4800daf4aa",
    "src/models/mamba_query_observability/model.py": "0b611b526ae9b6274daad6d6cd1de254b21f3d2d5058750b962c96f0dd6a0a4d",
    "src/models/n1_history_query/model.py": "532155990787149100f666a6afd47b78e4b14b3bf65e6e8037ba3e1502c0505d",
    "src/models/n35_dual_axis/encoders.py": "ad5cef335cd1850e15e08f796c4d662a275e5fc09fb7dcb8e7339517605034fa",
    "src/models/n36_change_context/encoders.py": "ea282dfe3fcb30b611400c0e3e864d83b6eae8c80ea8cd07abae39138e1b6e26",
    "src/models/n36_change_context/model.py": "172fff6f960a4075900ba85c34a2c0f28c53c6e3fb49ead9cc7d81a289cb2d07",
    "tests/test_battery_mamba_driver.py": "089f7ea63f030e4c773c2a5566f86b1f284ed032211df45a106936802785cf48",
    "tests/test_battery_mamba_model.py": "85cda02359fbf660551b90ba422ba8d876b475eab337c7b5f9f125d2ad7f8f00",
    "tests/test_battery_mamba_prefix_data.py": "0c0cc0f3c230fce95058d615aded2df7ca5c98df2796d678b5657c7e0dd44c7a",
    "tests/test_battery_mamba_readout.py": "dc9e6c90860d61ea1ad3f03b3301337e8cae59e84a8d065e5a06dd6c973e8997",
    "tests/test_battery_mamba_training.py": "0b0d2a57c331f3a8a12c4669a79b74299619c912cf86bac628167605f2ff4e9c",
    "tests/test_condition_generalization_data_ridge.py": "698927a03b5f0f26c247e986ae9a2c97ce5838357e09090901cb85f5d0cb24fb",
    "tests/test_condition_generalization_metadata_splits.py": "5f7b1966f6830b08b644f86679fc84d0b63e881c0c9f5f0f88628a8b0a414cfa",
    "tests/test_condition_generalization_statistics.py": "330a280b2e459a29eecf3fb8485f043ccd8e0e4c6e1029c203673c8394a53541",
    "tests/test_condition_generalization_training.py": "a71d245ca44475212042902649865bcca444af73b67af4b244f0e556e4fc62ed",
    "tests/test_mamba_flow_v2_data.py": "fb992c8f5376ef1b66ff65a591efbc97bda7db348273097058b14d780efca3a8",
    "tests/test_mamba_flow_v2_decision.py": "d14897790bd34713cb932217c9dfed96e9d7f2c075045e3ea904cc69a1528591",
    "tests/test_mamba_flow_v2_driver.py": "8bf442e8ed69322a513b0953c6e7f4c6ac8fb7e10015e6c6abfa30d6612edca8",
    "tests/test_mamba_flow_v2_model.py": "1f85bc859c3431f76a887cbaa058b2283c2f517db7e649ef3613dac21afc3b75",
    "tests/test_mamba_flow_v2_p0.py": "6c0bb75d907bbc9376cd2bedc5277de24c1da899512a5917307aba4c06955500",
    "tests/test_mamba_flow_v2_readout.py": "1078a0625e5343dd04729a0dc416d2bf3ea4395f3a785a6b67431a3e4708a7c1",
    "tests/test_mamba_flow_v2_train.py": "c1855efc733bb1f0e77b3807c70b4ace423ec4b59d031b5e35c02e17c30357de",
    "tests/test_mamba_qsr_data.py": "c30fc9d86c4f6df6bf88b2b7ab2a6aca2d2aa4d4ce053dc8e7390d845554d4c1",
    "tests/test_mamba_qsr_driver.py": "bb1d79bc67cb69a82909840b4f8efca4b74e743878f52f76d0e50dff9ddfb2d0",
    "tests/test_mamba_qsr_engineering.py": "0d13504f477884b76513a9b9ff5f34b4c508baf498a1ea5578763793b2e3aae8",
    "tests/test_mamba_qsr_gates.py": "dea06a2518742eb45326fa3a1c8e7fa7ce31eb25366621393b85e0548d0d4c9a",
    "tests/test_mamba_qsr_model.py": "a517356b082223aabb520e60c1797a6b278a651eb02acc619266703b11a7d064",
    "tests/test_mamba_qsr_readout.py": "4009ba0a5dd8cfc626f6d3c97eebb3948c9f51328c90cc7e98725c03e489d446",
    "tests/test_mamba_qsr_report.py": "ca89c9dd3fbc135eb89651055f98e210bb05ad902c26d29a50d0bc44c48f7184",
    "tests/test_mamba_qsr_train.py": "48dfa47dfc2147e8bd8b7ea94de50d53caf4b521849d3db59cda4e64aefe5084",
    "tests/test_raw_signal_strong_baseline_features_ridge.py": "7a16a56a6d533eb541d931e7d9805f506a9eb06841cbbf94647d96e4017bec52",
    "tests/test_raw_signal_strong_baseline_statistics.py": "705cdde1d3f59225fb292b11a06e9adfe0060e485183c9d1cfe59253441f94e1",
    "tests/test_raw_signal_summary_mlp_training.py": "e70d6367e8c32f6c2a05d747671cdb9177177c3c5523ce3db0ef72e82978a0b7",
    "tests/test_regularized_nonlinear_data.py": "21ca09873ea194432e4f7d879bb90f1618bdfc21ea58716c5469e35dabdc0ea6",
    "tests/test_regularized_nonlinear_driver.py": "e3eefee3e0d381ccd0d9a697448b7659f3c1a03be5c35c759d33315b80ecfaea",
    "tests/test_regularized_nonlinear_kernel.py": "e2ba0e53be4e8c3e6cc5739d12983ed69d33b2fda66425492c8c49b9291f8826",
    "tests/test_regularized_nonlinear_matr.py": "6a73640b9fcac8513fc9e8d6d9b2c49cded9a6384c0713ea62b19cbf64e23853",
    "tests/test_regularized_nonlinear_readout.py": "786e6ef1c568b777211611d589c67aa3c6864c20d0a2f3870ba7282f8bd76b9a",
    "tests/test_train_zero_column_data_barrier.py": "c7a67a9ded52f236e5b16a6c4e2e65e8dc86cbf90c72d65f878ddfcebf3a1448",
    "tests/test_train_zero_column_guard_ridge.py": "ea77c0a7a61ee33eaad8a5c17b27977853c750e955d06dd68fc8793fe4137ad6",
    "tests/test_train_zero_column_repair_driver.py": "44de85150248a166c0b4a4afb4c85cbc27bc56d43e58e2035b4361bcfa0d0126",
    "tests/test_train_zero_column_repair_intervention.py": "7cc328d68c6ac434190a11e7dc809a84c0c00faa360905049cd322ccf29b1aa1",
    "tests/test_train_zero_column_repair_statistics.py": "dfafc44e6720ce0a9c10b1cbbdb9d6656c97b77e764068ce3adf3c82520fb00c",
    "tests/test_train_zero_column_repair_training.py": "5224562fc0e2f862e9306a048d5961a0efec04547f8881fb9e9332f76b68d29f"
  },
  "command": "python -X utf8 -m pytest tests/test_mamba_qsr*.py -q --basetemp=<fresh workspace-private directory>",
  "initial_combined_pass": {
    "log_sha256": "0cbc2594df3cdd83cfae1b986a9695e846bba662eced1489125118bdbd2be8e9",
    "passed": 100,
    "wall_seconds": 31.93
  },
  "new_full_model_synthetic_optimizer_updates": 0,
  "pre_freeze_recovery_fixes": [
    "preserve all durable terminal receipts across repeated interruption",
    "refresh public ledger from authenticated 12-unit private ledger at seal",
    "rebuild missing public engineering view from authenticated immutable private cache without model calls"
  ],
  "recorded_time_unix": 1793275127.6679087,
  "source_data_debug_optimizer_updates": 0,
  "status": "PASS",
  "synthetic_scope": "mathematical/model backprop, toy optimizer restore and IO/barrier tests; no real-data optimizer or new test scoring",
  "test_log_sha256": "953f5cca2406d944c0f18fd9639d76b03c70a00c4516efa74c9d17e0df1f5797",
  "tests_failed": 0,
  "tests_passed": 104,
  "tests_skipped": 0,
  "wall_seconds": 30.19
}
~~~

已选权重的源内工程复核（仅格式化既有汇总，本报告没有重新前向/反向）：

| phase | 状态 | 通过模型 | 失败/不可审核 | query严格容差失败项 | 关键语义失败 |
| --- | --- | --- | --- | --- | --- |
| P1 | PASS | 12 | 0 | 0 | 否 |

| phase | G | 模型 | seed | source角色 | 电池 | 非有限 | 恰零C | 0<C≤1e−6 | C>1e−6 | C范数[0,.05,.5,.95,1]分位 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | G1 | QSR_FULL_A | 42 | source-train | 99 | 0 | 0 | 0 | 99 | [1.598349690437317, 1.8165841579437256, 2.073554754257202, 2.5181952238082888, 2.5751326084136963] |
| P1 | G1 | QSR_FULL_A | 42 | source-validation | 14 | 0 | 0 | 0 | 14 | [1.7847508192062378, 1.785819661617279, 1.9738913178443909, 2.3930144786834715, 2.4473836421966553] |
| P1 | G1 | QSR_FULL_A | 3407 | source-train | 99 | 0 | 0 | 0 | 99 | [3.08945894241333, 3.5435967683792113, 4.562264442443848, 5.008473825454712, 5.055334091186523] |
| P1 | G1 | QSR_FULL_A | 3407 | source-validation | 14 | 0 | 0 | 0 | 14 | [2.681729555130005, 2.973501217365265, 4.32488751411438, 4.9300577402114865, 4.933673858642578] |
| P1 | G1 | QSR_PROJECTED_A | 42 | source-train | 99 | 0 | 0 | 0 | 99 | [1.5668014287948608, 1.7896330118179322, 2.0872180461883545, 2.506796956062317, 2.606013298034668] |
| P1 | G1 | QSR_PROJECTED_A | 42 | source-validation | 14 | 0 | 0 | 0 | 14 | [1.7583460807800293, 1.763038170337677, 1.9910475015640259, 2.38862384557724, 2.3895246982574463] |
| P1 | G1 | QSR_PROJECTED_A | 3407 | source-train | 99 | 0 | 0 | 0 | 99 | [3.0653982162475586, 3.5379836320877076, 4.535714149475098, 4.984069204330444, 5.027953147888184] |
| P1 | G1 | QSR_PROJECTED_A | 3407 | source-validation | 14 | 0 | 0 | 0 | 14 | [2.691444158554077, 2.9817559838294985, 4.301004886627197, 4.901696252822876, 4.905324459075928] |
| P1 | G1 | QSR_BYPASS_A | 42 | source-train | 99 | 0 | 0 | 0 | 99 | [1.592781662940979, 1.7790650129318237, 1.9461133480072021, 2.306920552253723, 2.842364549636841] |
| P1 | G1 | QSR_BYPASS_A | 42 | source-validation | 14 | 0 | 0 | 0 | 14 | [1.8628753423690796, 1.8657369792461396, 2.0751272439956665, 2.6093493580818174, 2.776531219482422] |
| P1 | G1 | QSR_BYPASS_A | 3407 | source-train | 99 | 0 | 0 | 0 | 99 | [3.063063144683838, 3.508942437171936, 4.573178291320801, 5.028681659698487, 5.075646877288818] |
| P1 | G1 | QSR_BYPASS_A | 3407 | source-validation | 14 | 0 | 0 | 0 | 14 | [2.6278889179229736, 2.915580320358276, 4.3428380489349365, 4.935522031784058, 4.938923358917236] |
| P1 | G2 | QSR_FULL_A | 42 | source-train | 102 | 0 | 0 | 0 | 102 | [1.2510844469070435, 1.7378981292247773, 1.949333131313324, 2.459036755561828, 3.327876091003418] |
| P1 | G2 | QSR_FULL_A | 42 | source-validation | 12 | 0 | 0 | 0 | 12 | [1.9562137126922607, 1.9658365726470948, 2.0215587615966797, 2.304002320766449, 2.3051939010620117] |
| P1 | G2 | QSR_FULL_A | 3407 | source-train | 102 | 0 | 0 | 0 | 102 | [3.518880844116211, 3.8827696681022643, 4.791786432266235, 5.083150315284729, 5.088217258453369] |
| P1 | G2 | QSR_FULL_A | 3407 | source-validation | 12 | 0 | 0 | 0 | 12 | [4.814019680023193, 4.817839241027832, 4.905170440673828, 5.07154610157013, 5.073268890380859] |
| P1 | G2 | QSR_PROJECTED_A | 42 | source-train | 102 | 0 | 0 | 0 | 102 | [1.4818391799926758, 1.7659297049045564, 1.9475476145744324, 2.5160710573196408, 3.4940311908721924] |
| P1 | G2 | QSR_PROJECTED_A | 42 | source-validation | 12 | 0 | 0 | 0 | 12 | [1.931638240814209, 1.9402466773986817, 2.0065730214118958, 2.3547433614730835, 2.3554344177246094] |
| P1 | G2 | QSR_PROJECTED_A | 3407 | source-train | 102 | 0 | 0 | 0 | 102 | [3.536590576171875, 3.8971498012542725, 4.788264036178589, 5.071287131309509, 5.076526641845703] |
| P1 | G2 | QSR_PROJECTED_A | 3407 | source-validation | 12 | 0 | 0 | 0 | 12 | [4.806365013122559, 4.810441589355468, 4.896711826324463, 5.060177636146546, 5.061844825744629] |
| P1 | G2 | QSR_BYPASS_A | 42 | source-train | 102 | 0 | 0 | 0 | 102 | [1.8533878326416016, 1.9444869577884674, 2.056838870048523, 2.280548071861267, 2.33760404586792] |
| P1 | G2 | QSR_BYPASS_A | 42 | source-validation | 12 | 0 | 0 | 0 | 12 | [2.049429416656494, 2.0515794277191164, 2.064504027366638, 2.232450473308563, 2.2325069904327393] |
| P1 | G2 | QSR_BYPASS_A | 3407 | source-train | 102 | 0 | 0 | 0 | 102 | [3.5199460983276367, 3.8878695130348206, 4.826840162277222, 5.125362753868103, 5.131843566894531] |
| P1 | G2 | QSR_BYPASS_A | 3407 | source-validation | 12 | 0 | 0 | 0 | 12 | [4.8558669090271, 4.85934317111969, 4.935992240905762, 5.116051363945007, 5.1175312995910645] |

正式receipt保留每验证checkpoint、best验证事件、初值/代码/数据/scaler hash、optimizer/RNG/样本顺序恢复、独立selected复算和前几次U梯度。注册参数、有梯度参数均按张量统计，不是逐元素有效容量；A的零元数据列或CFIX失活自由度不能用注册数掩盖。实际C极小/恰零的影响以已产出的工程/源内汇总为准，未统计时保持UNKNOWN，不能据此指定失败原因。

本实现纯PyTorch dense SSD为O(L²)，不能借官方fused线性scan宣称效率。latent正谱仅限定指数传播，不保证最终SOH单调、有界、物理因果或SSM状态唯一对应LLI/LAM。零C的方向无唯一光滑延拓；欧氏正交依赖学习坐标；不同臂的共同适配、函数类和优化仍可能解释差异。

沿用旧支持审计，不重做P0：MATR72/128无监督query没有直接承载原test评分点，不能作为已证失败原因。MATR若执行仍为来源内协议留出重新训练，不是ISU到MATR零样本迁移；MG1/MG2可在另一划分担任source角色，不能称全局未见。预算B的MATR若只有旧Flow-A，它仅为较低信息参考，绝不冒充同信息Flow-B。

优势是明确零假设、严格CFIX等价、同初始化状态接口控制、源验证条件预算和强参考。风险是反复暴露开发域、两种子/少量组、近远端人口变化与来源条件差异，以及把可读状态方向误写成物理退化机制。

## 方法先例与可写/不可写结论

Mamba2原生动态C；2026 RC-Mamba已有未来条件化Δ/B/C；LatentODE已有初态到连续时间预测；PhyMamba已有老化条件化更新；BatteryMFormer已有电池条件查询；Li2025已有经验轨迹参数预测。因此不能将动态C或连续状态本身称为基础理论原创，也不能声称本轮已超过未按同合同重训的文献模型。核实来源及UNKNOWN见 [METHOD_AND_PRIOR_ART](METHOD_AND_PRIOR_ART.md)。

可以写：实际执行身份、匹配比较的数值与反例、额外正交接口在本合同下是否有预测增量、源验证授权和跨来源条件范围。不能写：首次电池Mamba、全部2048维被利用、物理退化已反解、冻结干预等于重训消融、两seed已证明独立泛化、已达到CCF B/A接受标准。

## 最终研究决定与停止

本轮没有预算在完整主要判据下获得足以晋级的同信息增量；关闭当前固定 C→query C 架构候选。保留所有内部正负对照与通用查询头信号，后续焦点转向数据合同和 source-transfer 条件，不自动增加 U/basis、谱、seed、loss、骨干或模块。

代数与执行复算的置信度取决于实际验收；预测增量不等于物理因果。本轮不自动启动outer、下一模型、更多basis/谱、mask修复、校准或新seed。

拓展思考：需要分开“接口有可读自由度”“这些自由度有预测价值”“它们比简单强预测器更必要”。

你可能想知道：CFIX的精确等价是工程阻断条件；它既不能代替重新训练消融，也不能使 independently trained FULL/PROJECTED 自动具有相同权重。
