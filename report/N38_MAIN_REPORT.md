# N38：层级多尺度 SADT 编码器架构实验


## 主结论

**24个正式forecasting训练已经完成，包括首轮16个与唯一一轮修正8个。本轮没有筛出稳定且优于参数匹配控制的多尺度编码器，保留已有SADT，不扩展多种子或更多域。**

A2相对SADT平均恶化0.0818pp，相对单尺度A3恶化0.1968pp。修正A2R相对SADT改善0.0520pp，但仅2/4域正向，且对A3R为0/4域胜出、平均恶化0.0192pp。因此不能将其平均增益归因为跨尺度交互，也不能据此宣称新论文模型或六baseline提升。以上是本轮四个内部任务的实际结果，非对所有多尺度方法的否定。

## 任务、结构与复现

父版本为最新 PCSA N37 `c4422c78`。完整结构、张量维度、公式、论文来源和固定训练配置见 [N38_ARCHITECTURE_AND_PROTOCOL.md](N38_ARCHITECTURE_AND_PROTOCOL.md)。输入与 BatteryLife 处理不变，使用全部原有 source-train，不使用 N37 的物理对齐筛选子集。K=100、原四层 Transformer、direct head、SOH100 anchor、原 masked MSE 和全未来 decoded MAPE 固定。原六 baseline、N37 及以前结果未改。

## 实际单种子筛选结果

四个既有 outer/inner 开发任务，seed2024。正增益表示 MAPE 降低，单位百分点。inner_domain 是源内未见 dataset，不是原 outer target test。

| inner_domain | A0 | A1 | A2 | A3 | A1_gain_pp | A2_gain_pp | A3_gain_pp |
|---|---|---|---|---|---|---|---|
| ISU_ILCC | 4.154381 | 4.340767 | 4.298259 | 4.178970 | -0.186385 | -0.143877 | -0.024588 |
| MATR | 2.717895 | 2.581949 | 2.596068 | 2.651840 | 0.135946 | 0.121827 | 0.066055 |
| Stanford_2 | 5.088824 | 4.907480 | 5.126761 | 4.572110 | 0.181344 | -0.037937 | 0.516714 |
| Tongji | 0.818975 | 1.124224 | 1.086088 | 0.917232 | -0.305248 | -0.267113 | -0.098257 |

## 实际参数与训练成本

未参与 direct forward 的旧 query/semantic 模块依照原实现保留；同时报告总参数和有梯度的有效参数，不能靠这些闲置参数配平。相同最多40 epochs和patience10，早停实际轮数不同；单epoch时间含原训练、验证和resume文件写入开销，非理论FLOPs。

| stage | cell | completed_fits | mean_mape_percent | active_params | encoder_params | total_params | mean_fit_seconds | mean_epoch_seconds | mean_epochs_ran | max_peak_vram_mb |
|---|---|---|---|---|---|---|---|---|---|---|
| screen | A0 | 4 | 3.195019 | 690784 | 81888 | 807652 | 19.764165 | 0.546044 | 31.750000 | 163.350098 |
| screen | A1 | 4 | 3.238605 | 660512 | 51616 | 777380 | 45.435858 | 1.129198 | 37.250000 | 681.592285 |
| screen | A2 | 4 | 3.276794 | 681795 | 72899 | 798663 | 60.168571 | 1.375331 | 40.000000 | 735.687500 |
| screen | A3 | 4 | 3.080038 | 681923 | 73027 | 798791 | 55.242808 | 1.292061 | 39.000000 | 770.122559 |
| revision | A2R | 4 | 3.143054 | 755619 | 146723 | 872487 | 39.056519 | 0.999613 | 35.000000 | 287.188477 |
| revision | A3R | 4 | 3.123854 | 755683 | 146787 | 872551 | 35.774929 | 0.908195 | 35.000000 | 325.248047 |

## 一轮针对性修正

修正设计及训练前冻结声明见 [N38_REVISION.md](N38_REVISION.md)。

## 一轮修正的实际逐域结果

| inner_domain | A0 | A2R | A3R | A2R_gain_vs_A0_pp | A2R_gain_vs_A3R_pp |
|---|---|---|---|---|---|
| ISU_ILCC | 4.154381 | 4.093460 | 4.087523 | 0.060922 | -0.005937 |
| MATR | 2.717895 | 2.769209 | 2.758290 | -0.051314 | -0.010918 |
| Stanford_2 | 5.088824 | 4.747746 | 4.725080 | 0.341078 | -0.022667 |
| Tongji | 0.818975 | 0.961803 | 0.924524 | -0.142827 | -0.037279 |

## 配对比较与负迁移

| stage | candidate | control | pairs | mean_gain_pp | positive_domains | worst_domain_gain_pp | positive_seed_means |
|---|---|---|---|---|---|---|---|
| screen | A1 | A0 | 4 | -0.043586 | 2 | -0.305248 | 0 |
| screen | A2 | A0 | 4 | -0.081775 | 1 | -0.267113 | 0 |
| screen | A3 | A0 | 4 | 0.114981 | 2 | -0.098257 | 1 |
| screen | A2 | A1 | 4 | -0.038189 | 2 | -0.219281 | 0 |
| screen | A2 | A3 | 4 | -0.196756 | 1 | -0.554651 | 0 |
| revision | A2R | A0 | 4 | 0.051965 | 2 | -0.142827 | 1 |
| revision | A3R | A0 | 4 | 0.071165 | 2 | -0.105548 | 1 |
| revision | A2R | A3R | 4 | -0.019200 | 0 | -0.037279 | 0 |

## 必要公平性检查

训练预算、数据及 source-only stats 沿用原函数。共同 history/head 参数从相同 seed 基模型初始化，新增 encoder 构造后恢复原 Torch/CUDA RNG；DataLoader generator 使用同seed。逐run保留训练顺序、代码与数据hash、source-val选中epoch、逐电池全轨迹指标、有效参数梯度记录和选中状态hash。A0_REPRODUCTION.csv核对旧SADT。A2/A3编码器参数仅差128（约0.18%），相同分支数和宽度，差异在卷积感受野及跨循环分辨率。A1较小，A3是针对A2的容量控制。

## 训练后融合行为

SELECTED_SCALE_GATES.csv保留真实selected checkpoint的融合均值及标准差，不以初始化行为代替训练后行为。以下权重在观察循环与曲线区段上变化，不是future-horizon gate；双向交互后各层已混合信息，权重不等于独立贡献或物理机制占比。

| stage | cell | inner_domain | seed | gate0_mean | gate1_mean | gate2_mean | gate0_std | gate1_std | gate2_std |
|---|---|---|---|---|---|---|---|---|---|
| screen | A2 | ISU_ILCC | 2024 | 0.290295 | 0.382004 | 0.327701 | 0.217691 | 0.158926 | 0.228289 |
| screen | A2 | MATR | 2024 | 0.252713 | 0.393622 | 0.353665 | 0.081921 | 0.155915 | 0.193332 |
| screen | A2 | Tongji | 2024 | 0.286668 | 0.265460 | 0.447872 | 0.137065 | 0.108708 | 0.215262 |
| screen | A2 | Stanford_2 | 2024 | 0.329043 | 0.305132 | 0.365825 | 0.128928 | 0.080833 | 0.133893 |
| screen | A3 | ISU_ILCC | 2024 | 0.319091 | 0.235240 | 0.445669 | 0.080795 | 0.107642 | 0.127811 |
| screen | A3 | MATR | 2024 | 0.443373 | 0.248579 | 0.308048 | 0.116925 | 0.078207 | 0.050752 |
| screen | A3 | Tongji | 2024 | 0.459384 | 0.322726 | 0.217890 | 0.306888 | 0.275379 | 0.119392 |
| screen | A3 | Stanford_2 | 2024 | 0.435858 | 0.334256 | 0.229887 | 0.281595 | 0.270941 | 0.136176 |
| revision | A2R | ISU_ILCC | 2024 | 0.116517 | 0.358129 | 0.525355 | 0.014323 | 0.035111 | 0.044108 |
| revision | A2R | MATR | 2024 | 0.114233 | 0.371648 | 0.514118 | 0.013410 | 0.056824 | 0.064863 |
| revision | A2R | Tongji | 2024 | 0.131612 | 0.271862 | 0.596526 | 0.018694 | 0.024457 | 0.028902 |
| revision | A2R | Stanford_2 | 2024 | 0.080621 | 0.162539 | 0.756840 | 0.007141 | 0.020541 | 0.023364 |
| revision | A3R | ISU_ILCC | 2024 | 0.298327 | 0.157915 | 0.543759 | 0.035390 | 0.026863 | 0.035964 |
| revision | A3R | MATR | 2024 | 0.399037 | 0.142038 | 0.458926 | 0.063788 | 0.022740 | 0.049115 |
| revision | A3R | Tongji | 2024 | 0.442933 | 0.155725 | 0.401342 | 0.049156 | 0.022356 | 0.041402 |
| revision | A3R | Stanford_2 | 2024 | 0.414557 | 0.154206 | 0.431237 | 0.028496 | 0.013070 | 0.036076 |

## 事实与失败原因假设

事实：A1/A2在Tongji对应任务的source-validation分别为1.8316%/1.9138%，优于A0的1.9444%，但inner Tongji分别恶化0.3052pp/0.2671pp，说明源验证改善没有转成该未见dataset的收益。A2对A3仅1/4域胜出；保留主路径后的A2R对A3R为0/4。学习gate存在变化、有效参数均获得非零梯度，因而不能把结果归为未训练的空分支。A3最好的平均增益主要来自Stanford_2，不满足至少3/4域正向。

理论推测：下采样可能平滑有用局部变化；多次通道LayerNorm与原raw特征幅度表示可能不匹配；多尺度卷积与原Transformer可能重复建模。修正控制也有平均改善，新增容量或优化变化可以解释部分收益，但未单独证明其因果来源。当前结果不能确认哪个失败原因占主导，更不能把性能差归为已证明的物理信息损失。

## 创新性、优势和风险

优势是把保留位置的圈内多感受野与100/20/5圈表示通过双向尺度传递连接，并在原SADT接口下做学习融合；不是叠加完整TimeMixer++或ModernTCN预测器。风险是该类卷积/尺度交互本身已有大量先例，组合实现不自动成立论文级创新；须同时胜过SADT和参数匹配控制，随后多种子及独立外域确认。单种子开发比较置信度有限，代码复现结论可核验。

## 下一阶段

本轮停止当前循环下采样多尺度家族，不再追加第二轮修正或改变筛选阈值。保留SADT作为主模型；若后续继续编码器创新，优先保持细粒度循环表达，把A3作为更强的结构控制，在独立新阶段检验曲线区段交互是否有价值，而不是默认增加更多尺度。该建议是未来设计方向，尚未实验。外域与六baseline论文主表没有重跑，未取得新的同协议主表提升。

本轮实现、四任务复现和计分证据置信度高；超出这四个单种子开发任务的泛化与创新性结论置信度低。

## 实际执行与文件

新 forecasting fits=24。小型resume检查点完成后删除；仅保留正式selected states在忽略的本机.cache目录，不保存冒烟曲线或额外raw副本。

原执行：`python -X utf8 scripts/prepare_n38.py`（只首次冻结），`python -X utf8 scripts/run_n38.py`，`python -X utf8 scripts/run_n38_revision.py`；汇总使用summarize_n38.py/decide_n38.py/finalize_n38.py。复现请使用 [N38_REPRODUCIBILITY.md](N38_REPRODUCIBILITY.md) 与 `scripts/reproduce_n38.py --fold-cache-dir <existing-cache> --stage screen --fit`，保持锁文件及已发布结果不变。Windows使用tslib Python，OMP/MKL/OPENBLAS线程4。


## 最终决策

```json
{
  "status": "STOP_CURRENT_MULTISCALE_FAMILY",
  "actual_forecasting_fits": 24,
  "initial_screen_fits": 16,
  "revision_fits": 8,
  "structural_revision_rounds": 1,
  "revision_candidate": "A2R",
  "revision_checks": {
    "mean_gain_vs_A0": true,
    "positive_domains_vs_A0": false,
    "worst_domain_vs_A0": true,
    "mean_gain_vs_matched_single_scale": false,
    "positive_domains_vs_matched_single_scale": false
  },
  "revision_vs_A0": {
    "candidate": "A2R",
    "control": "A0",
    "pairs": 4,
    "mean_gain_pp": 0.05196452223700565,
    "positive_pairs": 2,
    "unique_domains": 4,
    "positive_domains": 2,
    "worst_domain_gain_pp": -0.14282746081901854,
    "positive_seed_means": 1
  },
  "revision_vs_A3R": {
    "candidate": "A2R",
    "control": "A3R",
    "pairs": 4,
    "mean_gain_pp": -0.01920020128702188,
    "positive_pairs": 0,
    "unique_domains": 4,
    "positive_domains": 0,
    "worst_domain_gain_pp": -0.03727910756740882,
    "positive_seed_means": 0
  },
  "single_scale_revision_vs_A0": {
    "candidate": "A3R",
    "control": "A0",
    "pairs": 4,
    "mean_gain_pp": 0.07116472352402753,
    "positive_pairs": 2,
    "unique_domains": 4,
    "positive_domains": 2,
    "worst_domain_gain_pp": -0.10554835325160972,
    "positive_seed_means": 1
  },
  "expand_three_seeds_and_more_domains": false,
  "multi_seed_or_extra_domain_results_exist": false,
  "recommended_model": "EXISTING_SADT",
  "six_existing_baselines_modified": false,
  "N37_or_previous_results_modified": false,
  "independent_outer_confirmation_or_new_main_table_claim": false,
  "conclusion": "Averaged gain is insufficient without stable domain directions and matched-control superiority."
}
```
