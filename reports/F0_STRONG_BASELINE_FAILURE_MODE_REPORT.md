# F0 — Strong-Baseline Failure-Mode Audit

## 1. 完成状态与问题边界

**诊断已完成；工程审计通过与 failure 机制通过是两个独立结论。**

**核心发现：future acceleration/knee 是最强候选，ISU 内的 knee 电池平均 MAPE 明显更高，且强 restart 未消除这一原始差异。但同域比较仅有5块 knee/9块 control，严格匹配仅有1对，不能升级为跨 dataset 系统失败；RAW+SOH 歧义效应较小，shape oracle 只确认 sampled-horizon compactness。没有候选通过完整的架构放行门槛。**

本轮不设计或训练新网络。主审计为 K=100、RAW V/I/Q + SOH → GlobalConv → 4-layer Transformer → 原 direct anchored head（T1 A1 / H0D0），四开发折 × 三种子。指标来自各折的 source-validation，**不是 held-out target LODO test**。另复用同三种子的 absolute A0 和单种子 N4R restart，作为坐标与强优化敏感性检查。不能把单种子 restart 的数字与三种子均值排成跨预算模型榜单。

没有一个经统一协议确认的跨协议全局最强模型；本轮的“强 baseline”指干净、已三种子确认的 H0/A1 路径，及另列的更充分优化控制。以下结论不能代替十折三种子 sealed outer test。

## 2. Baseline 与预测复核

| Baseline | Seeds | 四折 source-validation dataset-macro MAPE (%) |
|---|---|---:|
| A1_clean_3seed | 42/2024/3407 | 1.746469332 |
| A0_absolute_3seed | 42/2024/3407 | 1.812707960 |
| N4R_restart_1seed | 2024 only | 1.685114238 |

12/12 A1 selected predictions 通过确定性恢复：从原初始化重放至**原来已选择的 epoch**，每 epoch 保留原 validation 调用顺序；initial state、selected state、epoch 和所有已重放 training-order hashes exact match，逐电池 MAPE 差异为 0。没有进行新 selection，没有保存 .pt checkpoint。A0/N4R 直接复用逐电池指标，没有重新训练。正式预测压缩数组与 hash 保留，支持事后复核。

## 3. 预先锁定的判据

### 3.1 Future knee 是事后 outcome proxy

对 decoded real SOH（0.8 + 0.2×encoded）使用 anchor 到最后有效观测点的轨迹；只保留 future ≥200 个有效点、覆盖率≥90%、净下降≥0.02 SOH 的电池。101 点重采样及 5 点 median smoothing 后，比较线性与连续 hinge regression；hinge 候选在未来跨度的 0.15–0.85，左右各≥30 cycles。

主标签要求 late/early loss ratio≥2（early loss 分母下限0.005/未来跨度）、slope acceleration≥0.03/未来跨度、相对线性 SSE 改善≥25%、additional post-hinge loss≥0.02；不接受早段明显上升（拟合 early loss <−0.005）。1.5/3.0 ratio 为预定敏感性检查，不根据误差选最佳定义。

这是透明的 capacity-trajectory 加速代理，**没有实现或冒称 Bacon–Watts / curvature knee algorithm，也没有识别实际电化学 knee pathway**。已有综述说明 knee 定义依赖坐标及识别方法，并存在不同潜在机制；curvature 文献也表明 knee 与 knee onset 需要区分。[Attia et al.](https://arxiv.org/abs/2201.02891), [Zhang et al.](https://arxiv.org/abs/2304.11671)。

Validation future SOH 用来给事后诊断 outcome 分组，不能作为部署输入或 architecture training 信息。观测终点不自动等于物理 EOL；缺测和截断均按 available observations 处理。

### 3.2 Early-history similarity / future divergence

在同 dataset 的 source-train 电池中，以 first-100 observable history 选 5 个邻居；训练阈值使用 leave-one-out，不使用 validation future 或预测误差。分别考察 SOH-only 与 RAW+SOH，后者才是当前 baseline 输入的主对应候选。RAW signature 为 10 cycle bins×V/I/Q×10 within-cycle regions，所有 standardization 仅 fit source-train。

相似邻域须处于该域训练 LOO fifth-neighbor radius 的下50%，且所有邻居 SOH100 差≤0.01；SOH-only 另要求 prefix RMS差≤0.005。至少三个固定 h∈{50,100,200,400,800} 各有≥3 个有效 train references，RMS future increment spread 超过该域训练相似邻域的75%分位才记为 high ambiguity。高歧义定义本身不读取 validation future。小域/不足相似邻域明确记不可估计。

该 score 衡量一个**预注册的压缩 observable metric** 下的经验近邻歧义；不能证明 full raw history 不可识别，也不能直接归因于 Transformer 表示丢失。

### 3.3 Shape oracle

Source-train fit centered PCA 于完整固定 horizon {50,100,200,400,800} 的 anchored increments，再用 validation 的真实未来系数做 rank-2/4 reconstruction oracle。它验证 sampled-horizon geometric compactness，不能验证系数是否可预测，也不等于整个生命周期的方差解释率。

### 3.4 Failure 放行 gate

同域对照须每侧≥3电池；mean same-domain excess≥0.5pp、risk ratio≥1.5、≥3/4 fold 与3/3 seed均值正向、至少15块 distinct exposed batteries、至少3个可比较 dataset；同域 SOH100±0.02、future available length ratio≤1.5 的匹配对照在≥3/4fold仍正向；battery-cluster bootstrap 调整 domain/fold、SOH100、log available length 后95%CI下界>0；单种子强 restart 的未匹配和匹配 excess 均为正。

重复 folds/seeds 的同一电池不能当作独立样本。Bootstrap 先取 battery/fold 内 seed 均值、每电池总权重相同，2048 次按 dataset 分层抽 unique batteries，重复 fold 共享抽样倍数。CI 是条件于这些开发电池及固定模型的 descriptive uncertainty，不涵盖新 dataset 泛化或架构因果效应。

## 4. 主候选结果

| Regime | Exposed MAPE | Control MAPE | Excess pp | Risk ratio | Positive folds | Positive seeds | Matched excess pp | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Future knee / acceleration | 3.1878 | 1.6154 | 1.5724 | 1.99 | 3/4 | 3/3 | 不可估计 | FAIL |
| RAW+SOH 近邻未来歧义 | 2.1795 | 1.8561 | 0.3234 | 1.18 | 4/4 | 3/3 | 0.1499 | FAIL |
| SOH-only 近邻未来歧义 | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0/4 | 0/3 | 不可估计 | FAIL |
| Rank-2 shape reconstruction outlier | 不可估计 | 不可估计 | 不可估计 | 不可估计 | 0/4 | 0/3 | 不可估计 | FAIL |

不同 regime 可比较的域/电池集合不同，因此表中 exposed/control MAPE 不能作为彼此模型排名；它们是各自有足够双侧 coverage 的同域风险。未可估计的 fold 不代表反向效果。

**核心覆盖限制：573 个 A1 fold-seed battery rows 实际只有 56 块 distinct source-validation batteries。Future-knee 的同域 excess 仅在 ISU_ILCC 可估计：5 块 knee、9 块 non-knee，重复于3个训练fold及3seed；在 ISU-held-out fold 中这些电池不属于 source-validation。其他多数 dataset 的有效电池全部同属 knee 或 non-knee，无法区分 regime 与 dataset identity。**

主 knee gate 下严格匹配仅剩1块 unique exposed battery、1块 unique control，低于每fold≥5 matched cases要求；表中的 matched 不可估计是 lack of overlap，不是已证明 matched gain 为零。RAW+SOH 歧义可双侧比较的主要域为 Stanford_2。

### Coverage、调整与强优化敏感性

| Regime | All distinct exposed / actually in same-domain contrasts | Comparable domains | Adjusted excess pp [95% CI] | Restart raw excess pp | Restart matched excess pp |
|---|---:|---:|---|---:|---:|
| Future knee / acceleration | 30 / 5 | 1 | 1.1321 [0.2641, 2.7945] | 1.7063 | 不可估计 |
| RAW+SOH 近邻未来歧义 | 7 / 4 | 1 | 0.0948 [-0.3842, 0.5061] | 0.3496 | 0.1160 |
| SOH-only 近邻未来歧义 | 6 / 0 | 0 | 0.4183 [-0.2290, 1.3501] | 不可估计 | 不可估计 |
| Rank-2 shape reconstruction outlier | 3 / 0 | 0 | 不可估计 [不可估计, 不可估计] | 不可估计 | 不可估计 |

Knee 的强 restart 原始同域 excess 仍为正（约1.706pp），但其匹配对照不足，因此 stronger-restart gate 记未通过：这是缺少匹配证据，不是 restart 已消除该 failure。调整回归利用全部 eligible batteries，但有域内 outcome variation 的主要是 ISU；不能把其 positive CI 解释为多个 independent domains 的复制。

### 未通过的具体原因

- **Future knee / acceleration**：FAIL；未过项：unique_battery_coverage, domain_coverage, matched_fold_stability, stronger_restart_positive。
- **Knee ratio 1.5 sensitivity**：FAIL；未过项：unique_battery_coverage, domain_coverage, matched_fold_stability, adjusted_ci_positive, stronger_restart_positive, structural_candidate_appropriate。
- **Knee ratio 3.0 sensitivity**：FAIL；未过项：large_excess, large_risk_ratio, fold_stability, seed_stability, unique_battery_coverage, domain_coverage, matched_fold_stability, adjusted_ci_positive, stronger_restart_positive, structural_candidate_appropriate。
- **RAW+SOH 近邻未来歧义**：FAIL；未过项：large_excess, large_risk_ratio, unique_battery_coverage, domain_coverage, adjusted_ci_positive。
- **SOH-only 近邻未来歧义**：FAIL；未过项：large_excess, large_risk_ratio, fold_stability, seed_stability, unique_battery_coverage, domain_coverage, matched_fold_stability, adjusted_ci_positive, stronger_restart_positive, structural_candidate_appropriate。
- **Rank-2 shape reconstruction outlier**：FAIL；未过项：large_excess, large_risk_ratio, fold_stability, seed_stability, unique_battery_coverage, domain_coverage, matched_fold_stability, adjusted_ci_positive, stronger_restart_positive, structural_candidate_appropriate。

## 5. Selected prediction 的 knee 行为

True future-knee 行共有 306 个 fold-seed battery appearances；这是重复模型观测数，不是独立电池数。下面的 pooled 行均值仅描述 selected predictions：

- 未被同一 proxy 标为 knee 的比例：43.79%。
- True knee 前 MAPE：1.0665%；knee 后：5.1450%。
- Knee 后 signed SOH bias：3.4193 pp；正值表示预测 SOH 偏高、低估退化。

这些 outcome-aligned 描述使用真实 knee 与 observed future mask。后期 error 增大也可能源于 horizon 变长，故它们不能替代同域长度匹配与 cluster-adjusted gate。

## 6. Shape 与相似性诊断的解释边界

| Rank | Complete-case train EVR, fold mean | Validation reconstruction oracle MAPE (%) |
|---|---:|---:|
| 2 | 0.9593 | 0.4030 |
| 4 | 0.9964 | 0.1252 |

低 rank oracle 与 direct forecast error 不是同一个问题：前者可以读取真实 future coefficients，后者只能读取 history。既有 basis/factorized decoder 的负结果仍然有效，F0 不因 oracle 好而放行 manifold 模块。

Illustrative figures 按 exposed battery 的平均 error 选择每域最多一个案例，参考电池始终按 observable history 最近邻选取；case selection 不是 regime 定义，也不是量化 evidence 的样本筛选。可复核清单与 curve CSV 同步保存。

## 7. 结构缺口与行动结论

**没有候选同时通过 magnitude、跨 fold/seed、覆盖、匹配、cluster uncertainty 与强 restart 检查。当前不放行新的 knee/regime/shape/encoder 模块。**

FAIL 不等于电池没有 knee 或没有相似历史未来分化；它表示本开发样本与预注册定义不足以支撑“当前强模型在该 regime 下稳定系统失败”的架构依据。

已检查 active forward：GlobalConv cycle compression、4-layer self-attention、masked-mean pooling 和 128-output direct head，随后加同电池 SOH100；没有显式 knee hazard、regime transition state 或训练期相似历史分歧约束。**缺少显式模块不等于没有隐式表示；本轮不能定位因果失败发生在 encoder 还是 decoder。**

## 8. 优势、风险与置信度

**优势**：未换模型；原 selected states exact recovery；阈值在误差分析前锁定；同域比较、长度/状态匹配、三seed与battery-cluster复核；更强restart作为额外守门。

**风险**：开发 source-validation 已多次用于选择模型，本轮是 exploratory post-selection audit；未来 knee 是事后标签，压缩 raw 邻域不是 full-history identifiability theorem；小域无法双侧估计；控制复用和近邻重叠减少有效独立信息；固定 absolute horizons 偏向足够长寿电池；不提供 sealed outer-test 或机制因果证明。

置信度：对当前产物复核与 gate 结果为**高**；对特定可用开发 cohort 的 regime 描述为**中**；对新域泛化、物理 knee pathway 与新 architecture 效力为**低/未验证**。

## 9. 复核入口

```powershell
# 已恢复的 selected predictions 可复用；没有 .pt。
D:/Anaconda/envs/tslib/python.exe scripts/recover_f0_selected_predictions.py
D:/Anaconda/envs/tslib/python.exe scripts/run_f0_strong_baseline_failure_audit.py
```

- `configs/F0_STRONG_BASELINE_FAILURE_MODE_LOCK.json`：运行前判据。
- `results/f0_strong_baseline_failure/FAILURE_GATES.json`：逐项机制gate。
- `results/f0_strong_baseline_failure/F0_COMPLETION_AUDIT.json`：工程完成。
- `battery_error_regimes.csv` / `contrasts_per_domain.csv` / `matched_battery_pairs.csv`：完整 battery 与控制明细。
- `cluster_adjusted_contrasts.csv` / `train_only_thresholds.csv`：不把重复 seeds/folds 当独立样本。
- `recovery/**/RECOVERY_GATE.json` / `selected_predictions.npz`：原模型预测复核。

## 拓展思考

若只有某个 dataset 的 subgroup 有风险，下一步应先复核该域数据/工况覆盖及可观察 precursor，不能把 dataset identity 重新包装成跨域物理机制。

## 你可能想知道

真正决定模块是否值得做的是：失败在强优化 baseline 与相同可用信息下是否仍存在，以及其 precursor 能否从前100 cycles稳定识别。F0 的 outcome 分组不能自行回答后者。
