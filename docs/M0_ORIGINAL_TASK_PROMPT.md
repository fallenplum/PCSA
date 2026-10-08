# M0 — Anchored Mamba2 Fair Revalidation

> **直接交给 Codex 执行的实验任务书**  
> 仓库：`fallenplum/PCSA`  
> 研究目的：在当前最强、可复验的 **RAW+SOH / true-SOH anchored direct trajectory** 任务路径上，严格公平地复验官方 residual Mamba2，判断 Mamba2 值不值得成为下一阶段退化状态条件化架构的 backbone。  
> **当前阶段只执行 M0：不要提前开发 DC-Mamba、动态状态条件化 SSM、MoE、物理积分器或其他创新网络。**

---

## 0. 执行方式与硬约束

你是项目的实验执行代理，不是只写实验计划的顾问。请 **实际阅读代码、实现测试、运行可行实验、完成审计、生成证据报告**。如果环境缺数据、GPU、官方 `mamba_ssm` 或运行时间无法满足，必须停止相应训练并明确报告 `BLOCKED_*`；禁止伪造实验、伪造日志、假设训练已经完成。能执行的测试和审计应先完成。

1. **先定位实际仓库根目录及当前 Git 状态**，记录 `git remote -v`、`git branch -a`、`git rev-parse HEAD`、`git status --short`。检查 `main` 和 `codex/n6-baseline-preserving-lifetime-shape-decoder` 的真实文件与相应 commit SHA；只读审计旧分支，**禁止覆盖、清理、重置现有工作树**。如当前已含比上述分支更新的合法实验，须审计版本关系后决定工作基线，不得盲目 checkout 旧版本。优先在独立 `codex/m0-anchored-mamba2-fair-revalidation` 分支或 worktree 开发，若同名分支已存在，使用不冲突的唯一分支名。
2. 不要修改锁定的 Li LODO 语料、真实数据集身份、split、评估协议或已有实验结果。严禁修改历史 `results/` 中的证据，新的结果全部进入 M0 独立目录。
3. 本轮仅访问 **source-train / source-validation**。四个开发配置 `HUST / ISU_ILCC / RWTH / MATR` 的名字表示该配置的 *held-out target fold ID*，**评估只针对该配置下剩余 source datasets 的 validation batteries**。不得将被留出的 HUST/ISU/RWTH/MATR target-test 电池加载到模型输入、选参、统计、误差诊断或绘图中。不得执行正式十折 outer LODO 或 Na/Zn zero-shot。验证集上的多次探索不得包装成外部泛化结论。
4. **研究问题不能偷换**：`K=100`，输入严格限定前 100 个循环可观测信息；预测第 101 个循环之后到有效观测终点的 SOH 轨迹。未来 SOH 仅用于 source-train 的监督训练与 source-validation 的模型选择/诊断。不得在输入、时间归一化、query 构造中使用真实 EOL 或 target-future 信息。
5. 本轮从头训练（scratch supervised）；不得引入旧阶段 Moirai LoRA 预训练表征、N7 MCRM 额外预训练、额外优化 restart、N13 趋势修正等组件。所选 strong baseline 与 Mamba variant 的监督训练、输入和解码流程必须一致。
6. **严格执行而非汇报计划**：先完成 P0；P0 PASS 后完成 P1 四折单种子筛选；只有 P1 触发预注册条件才执行 P2 三种子确认。未触发时输出 `M0_STOP` 而不是继续改网络。原则上先跑真实 P1，不准只跑 smoke 就写 `DONE`。
7. 若用户当前机器 GPU/CPU 资源不足，应记录 profile 与剩余任务清单，给出安全续跑命令，并明确 `PARTIAL`，不得假装已经训练。

## 1. 必须精读的仓库证据（P0 的第一部分）

按顺序阅读源码和报告，写 `audit/M0_EVIDENCE_LINEAGE.md`：

- `docs/01_PROBLEM_AND_PROTOCOL.md`、`docs/03_PCSA_ARCHITECTURE.md`、`docs/04_RESULTS_AND_LIMITATIONS.md`、`README.md`。
- `report/N3R_RESIDUAL_MAMBA2_REPAIR_REPORT.md`、`report/N3_MAMBA_REPORT.md`、`configs/N3_BACKBONE_LOCK.json`、`configs/N3_H1_MAMBA2_LOCK.json`。
- `src/models/n3_history/model.py`、`src/models/n3_history/mamba2_backbone.py`、`src/models/n3_history/transformer_backbone.py`。
- `report/T1_MULTISEED_WITHIN_DOMAIN_REPORT.md`、`configs/T1_MULTISEED_WITHIN_DOMAIN_LOCK.json`、`scripts/run_t1_target_coordinate_matched.py`、`scripts/run_t1_multiseed_within_domain.py`。
- `src/models/n1_history_query/model.py`，尤其 `CycleEncoder`、`HistoryBlock`、`N1HistoryQueryModel`、`interpolate_queries`。
- `scripts/run_n1a_input_attribution.py`、`scripts/run_n6_factorized_decoder.py`、`scripts/run_n7_pretraining_audit.py`，重点检查 `N1A-V4_SOH_RAW`、`n7.build_base`、`DIRECT_CONFIG`、`QUERY_INDICES`、masked future MSE。
- `reports/N13_TREND_CONDITIONED_CORRECTION_REPORT.md`、`configs/N13_OUTER_LODO_LOCK.json`，只作为后续研究背景；**M0 不允许复用其 correction**。
- `report/N4R_OPTIMIZATION_DECOMPOSITION_REPORT.md`，尤其注意旧正增益曾由第二阶段 AdamW restart 解释。

要写清楚三个容易混淆的基线（**严禁把其结果混为同一训练协议**）：

| 来源 | 定义 | 旧报告数字（仅供身份/口径审计，不可作为本轮新结果） |
|---|---|---|
| N3R | N1A-V4 + absolute SOH trajectory 的旧 history backbone 对比，seed=2024 | Transformer 1.827311%；修复后的 residual Mamba2 1.925552% |
| T1 A1 / H0D0 | N1A-V4 + `SOH_K + direct residual queries` 的强锚定基线 | seed=2024 四折均值 1.757861%；3-seed 四折均值 1.746469% |
| N13 | 在 T1 强基线上另加小型趋势条件解码修正 | 3-seed 开发集均值 1.689896%，但不是纯 backbone 比较 |

请从实际运行时源代码验证当前 `H0D0` 的精确图、参数量、位置编码、target encoding、query 位置与优化过程。若当前 branch 与报告不一致，**以实际可追溯的锁文件和源代码为准**，创建兼容性审计，不得通过硬改指标或“修补日志”强行复现。特别注意“GlobalConv”在历史文档中的命名，不能根据文字推断网络层定义。

## 2. M0 要回答的科学问题

- **Q1：** 用同一个 SOH 锚定 direct decoder 替换旧 N3 absolute decoder 后，标准 Mamba2 与 Transformer 的准确率差距是否缩小？
- **Q2：** Mamba2 是否需要显式可学习的 cycle-position embedding，还是其固有顺序状态更新已经足够？
- **Q3：** 观察到的性能差异是否至少部分可由训练容量、有效参数量、随机初始化、相同观测信息、优化预算或模型选择造成？
- **Q4：** Mamba2 有没有一致的 prefix-length / forecast-horizon 误差特征，值得后续为“退化状态条件化记忆更新”设计专项实验？
- **Q5：** 对 K=100 的实际前向推理与训练，Mamba2 是否有可测的资源优势？**不预设其一定更快。**

M0 **不证明** 动态电化学状态、knee 识别或 DC-Mamba 创新机制；只判断后续研究是否值得投入。

## 3. 冻结任务/数据/评价合同

### 3.1 输入

- 使用与 T1 `N1A-V4_SOH_RAW` **逐字节语义一致**的前缀输入：`cycle_curve_data` 通道契约（V/I/Q/within-cycle coordinate，具体以已审计源码为准），外加 `soh_input` 对应的可观测 q/SOH，CE/EE 在归一化后按原协议关闭；不启用 N1A-V0 的额外 CF。
- 每样本前 `K=100` 个 cycles；curve 常见张量形状 `[B,100,4,300]`；`cycle_mask` 形状 `[B,100]`；需与实际语料核实，不得强行 reshape 丢数据。
- `SOH_K` 必须读取 **同一物理电池第 100 个可见循环（Python `CONTEXT-1` 索引）** 的编码坐标，不能读取第 101 个点、目标域均值或真实 EOL。
- 归一化均值/标准差仅由相应 fold 的 source-train batteries 计算；source-validation 与 outer test 不能参与统计估计。
- `Tongji1/2/3` 合并为真实 `Tongji` domain；沿用 canonical IDs，禁止按文件名前缀构造伪域。
- 不得把 future targets/EOL 作为 forecast query 的时间比例因子；128 个 query 使用原固定物理循环 grid（经代码审计确认），插值至固定 horizon=5000，评价使用有效未来 mask。

### 3.2 数据划分与计算指标

- Development folds：`HUST`, `ISU_ILCC`, `RWTH`, `MATR`。优化 seeds：先 `2024`，若 P1 PASS 才补 `42,3407`。
- 训练用 source-train；early stopping、checkpoint selection 和所有 M0 决策只用 source-validation。绝不评估 target-test。
- 使用与 T1 相同的 masked-query MSE 训练，训练损失只覆盖 `t > 100` 且标签有效的 future 查询位置。掩码乘积与求和必须在 float32 完成，检查 AMP float16 overflow。
- 主结果为每个 **held-out fold 配置下，source-validation 域等权宏平均**未来 MAPE；先按每节物理电池算 future-only MAPE，再按 source dataset 等权，再跨 4 个 held-out fold 配置等权。三种子确认时应先在 `(fold, battery_id)` 内平均 seed，再按 dataset 和 fold 聚合。重复出现在多个 fold 配置的同一电池不能被当作独立新电池用于推断。
- 指标补充：MAE / RMSE、tau50/tau100/tau200 可观测 horizon、long-horizon 条件统计、per-source-domain risk std/max、per-battery prediction error、全局和相对偏差、参数数量/训练时长/显存。缺失 future 点按 mask 排除，绝不能补零后计入。
- 指标名称显式区分 `development_source_validation` 和 `sealed_outer_test`。如果需要 bootstrap，使用分层/聚类重采样并保留同一 battery 在不同fold配置的关联；少量 domain 时不能将狭窄 CI 解释为对新 domain 的充分覆盖。

## 4. 模型候选：最小改动、严格归因

### R0 — `T0_ANCHORED_TRANSFORMER`（唯一主基线）

- 与 T1 `A1_true_anchor` / 后续 H0D0 严格一致：合法 CycleEncoder → 4-layer Transformer → `masked mean` → 原 128-query direct head。
- 预测：`yhat_query = SOH_100 + D0(masked_mean(history))`。
- 保留 H0 原有 learnable position embedding；不能为了“统一 Mamba”擅自改动 Transformer。
- 必须核对 T1 的 loss、训练、val 选择和 query grid。允许无修改复用已有 **同一源码/同一数据/split/optimizer/seed/evaluator** 的 12 个 H0D0 source-validation artifacts，但需逐项验算 config、source commit、checksum/identity、metric；缺证据时重训练而非机械引用 1.746469%。至少在 P0/P1 中做一个 H0 `seed=2024` 的 exact reproduction probe：若实际代码或环境不支持精确重现，应记录偏差来源，并在匹配 runner 中重训 R0 配对。

### R1 — `M1_ANCHORED_MAMBA2_NATIVE`

仅将 R0 的 Transformer **history mixer** 换为仓库 N3R 修复后的 **官方 residual Mamba2**：

- `d_model=128`，`layers=4`，`d_state=64`，`d_conv=4`，`expand=2`，`headdim=64`，`use_mem_eff_path=True`；以已验证的 `mamba_ssm.modules.block.Block`、LayerNorm、residual carry、末端 residual+norm、官方 output projection rescaling 为基础。
- **不得**重新使用旧 N3 的 bare-mixer 直接串联版本；不得用自写简化 SSM、PyTorch RNN 或 `mamba_ssm` import 失败时的静默 fallback。
- 保持与 R0 相同的 CycleEncoder、SOH 输入、masked mean、direct head、真实 SOH anchor、损失、数据 loader、optimizer 和选择规则。
- Native 变体不启用 learnable cycle position；其位置依赖来自有序选择性状态更新。
- 注意 `Mamba2` 混合有内部卷积与 residual carry；对 mask、padding、窗口统计进行前向安全审计。**不同网络的全模型 initial hash 本就不能相同**，只要求相同语义的共享模块（CycleEncoder / direct head）在每组 fold/seed 中共享相同初始化；保存共享模块 initial hash 与独立 mixer hash。

### R2 — `M2_ANCHORED_MAMBA2_POSITION`

- 与 R1 完全相同，但输入 history Mamba2 前 **增加与 R0 同形状、同初始化策略的 learnable cycle position embedding**。
- 不改其他结构，也不引入额外 position-based decoder。对比 R2-R1 是明确的显式位置编码对照，而不是“升级版 Mamba”。
- 参数量自然会多一小部分；记录 active parameter count，不能声称严格同参数。

### R3 — `M3_ANCHORED_MAMBA2_CAPMATCH`（P0 可行时添加，条件性容量对照）

- **仅在训练前**进行不访问数据标签的结构容量搜索：固定 `d_model=128`、`layers=4`、`headdim=64`、`d_conv=4`、同一个编码器/decoder；可尝试 `expand∈{2,3,4}`、`d_state∈{64,128}`，用官方 Mamba2 实例化测量 active-forward 参数量。
- 选择与 R0 **active-trainable parameter count 最接近且差异 ≤5%** 的单个配置；同差异时选小配置。所有尝试与被选配置写入 `audit/M0_CAPACITY_CANDIDATE_GRID.json` 和冻结锁文件；**绝对不运行这些候选的验证集训练来筛选配置**。
- 如果上述参数格没有合法的 ≤5% 方案，R3 记为 `NOT_AVAILABLE_CAPACITY_MATCH`，不要偷偷增加层数、更换 readout 或额外添加 adapter，也不能把 R1/R2 当成严格参数匹配。
- R3 不加显式位置编码，故是 R1 的近容量控制；它与 R1 的差异仍包括状态配置，报告时必须承认这一限制。

> **禁止额外 variant**：本轮不做 bi-directional Mamba、多尺度 Mamba、trend-conditioned selective-Delta、hybrid Transformer-Mamba、额外 MLP correction 或预训练。不得在查看 P1 结果后新增候选、搜索 hidden/state/window/learning rate。

## 5. 训练协议与数值审计

锁定为与 T1 配对的配置，只有 N3R Mamba 官方运行依赖可以做必要的兼容性修复：

```text
input_variant     = N1A-V4_SOH_RAW
context_cycles    = 100
horizon           = 5000
query_count       = 128
history_layers    = 4
optimizer         = AdamW
lr                = 3e-4
weight_decay      = 1e-4
batch_size        = 32
max_epochs        = 40
patience          = 10
gradient_clip     = 1.0
loss              = masked future query MSE, float32 reduction
val_selection     = source-validation dataset-macro future MAPE
single_seed       = 2024
confirm_seeds     = [42, 3407] if and only if P1 gate PASS
```

- `R0/R1/R2/R3` 的每个 `(fold,seed)` 使用相同 canonical IDs、source statistics、batch order 与 checkpoint 选择口径。固定 `torch/numpy/CUDA` seeds；记录 PyTorch/CUDA/mamba_ssm/transformers 版本及 GPU 名称。
- 使用同一可读训练入口，显式 `variant` 选择。禁止 R0 走旧 runner、R1 走新 runner 后直接比较，除非严格逐字段审计证明优化器、输入、数据顺序、loss 与 evaluator 等效。
- R0/R1 共同模块相同初始化：建议先构建一个冻结的随机初始化模板或显式复制相同 `cycle_encoder`/`direct_head` 参数，再独立实例化 mixer。必须记录 hash；避免由于不同模型构造顺序导致“同 seed 但共享参数初始化不同”。
- 如 AMP 使官方 Mamba kernel 出现 NaN/Inf，先定位并记录最早异常，尝试确定性、安全的 float32 路径；**R0 必须在一致的精度设置下重跑**，不能把 FP32 Mamba 与原 FP16 H0 数值结果当作完全同协议。任何 kernel fallback 或数值路径变化写入 manifest。
- 独立测量 wall time、每 epoch training time、峰值 allocated/reserved GPU memory、推理速度；设相同输入 `B=1/16/32, K=100`、同设备同精度，预热和计时循环后同步 CUDA，至少 30 次推理记录 median/IQR。不要从理论 O(K) / O(K²) 直接推断本任务吞吐，训练还应记录完整 dataloader 和 forward/backward 的耗时以识别瓶颈。

## 6. P0 — 训练前审计与测试（必须 PASS 才能启动 P1）

建立 `configs/M0_ANCHORED_MAMBA2_LOCK.json`，由人工可读字段和 SHA256 锁定上述候选、参数、四 folds、优化、止损门槛。另生成：

- `audit/M0_GIT_PROVENANCE.md`：branch/HEAD SHA、工作树状态、来源文件 SHAs、环境版本、是否有未提交变更、data/cache 是否只读。
- `audit/M0_DATA_LINEAGE.json`：fold、split hash、train/val/test 物理电池 ID 集合 hash 与数目、canonical dataset 分布、预处理 stats 来源；不能把 target test IDs 关联其 SOH 数值读入程序。若数据文件整体加载进内存，必须证明 test 索引从未进入 stats、Dataset、train/evaluate 和绘图逻辑；禁止打印 target-test metrics。
- `audit/M0_ARCHITECTURE_AUDIT.json`：全模型实例化/active-forward/trainable 参数数、分模块参数数、R0 shared init identity、R1/R2 official Block correctness、mask/cycle coordinate contract、position 有无、query-grid hash。
- `audit/M0_CAPACITY_CANDIDATE_GRID.json`：R3 预注册容量候选参数量与选择结果，仅参数信息无 val 指标。

**必须自动化的单元测试**：

1. `t=100` 对应第 100 个已观察循环，预测第一未来 t=101，target mask 完全排除已观察点；unit test 使用明显的哨兵值验证 off-by-one。
2. 同一物理电池 anchor 与 `soh_prefix[:,99]` 严格一致；把测试集未来 SOH 全部替换成 random sentinel 时模型输入/预测不变（测试使用 synthetic tensors，不读取真实 outer test）。
3. 训练数据归一化仅 fit source-train；source-validation 列不进入 stats；train/val battery IDs 不重合，目标 held-out dataset 不进入 source indices。
4. R0 / R1 / R2 使用完全相同的 query grid、masked mean pooling、未来标签、loss、评估；相同共享模块初始参数 hash 相同，模型 forward shape `[B,128]`；预测可还原到固定 `[B,5000]` horizon，无 NaN/Inf。
5. 官方 residual Mamba2 正确使用 Block residual carry/normalization；反向传播非零且梯度有限；`mamba_ssm` 缺失时 hard fail。
6. 对 trailing padding 进行遮蔽不变性检查：修改无效位置的输入不应改变有效输出（允许数值容差 1e-6 或根据精度重新锁定）；针对非连续 mask 的情形明确处理或 hard fail，不能靠抹零假装没有影响。**尤其检查内部卷积和 final residual 的 padding 路径**。
7. 对全部 loss reduction 在 AMP 下的 `float32` 正确性和无溢出进行测试。
8. Smoke (`--smoke`) 只能使用合成输入或 source-train/source-val 小批次，不产生可被当成正式结果的 `COMPLETE` 标记，不能污染 P1 正式结果目录。
9. 可恢复性：同一个 cell `--resume` 不重复写已完成 fit；中断仅保留 `PARTIAL`；日志至少每 epoch 写一次，结束后有可验证 `COMPLETE.json`。

如果 `mamba_ssm` 安装失败、CUDA 不匹配或 kernel 编译失败，提供**基于当前环境**的修复建议，禁止宣称训练成功；不要随意升级 PyTorch 导致历史环境无法复现。

## 7. P1 — 4 fold × seed 2024 开发集对照（真正执行）

### 7.1 覆盖与训练顺序

1. R0：优先审计既有 T1/H0D0 2024 结果；如与本轮严格一致则复用并补最小 exact replay 证据，否则同 runner 重训 4 fits。
2. R1、R2：每组各 `4 folds × 1 seed = 4 fits`；全部执行。
3. R3：P0 存在容量匹配配置时另跑 4 fits；否则只报告不可用。运行前即冻结所有候选。
4. 若 R0 的旧指标已被复用，应专门记录 **旧 artifact identity + 新 Mamba runner 对齐审计**；一旦不能证明匹配，不允许旧 R0 作为主对比。
5. 每个 fit 保存 validation per-battery CSV、每 epoch training history、manifest、selected epoch、参数/内存/耗时、初始模块哈希。不得将 source-validation checkpoint-selection 后测试 target domain。

### 7.2 核心评价表

每个 variant 必须至少提供：

| Variant | Fold | Seed | source-val MAPE | gain=R0−candidate (pp) | selected_epoch | active params | train_wall_s | peak_vram | status |
|---|---|---|---|---|---|---|---|---|---|
| R0/R1/R2/(R3) | HUST/ISU_ILCC/RWTH/MATR | 2024 | 数值/NA | 数值/NA | 数值/NA | 数值 | 数值/NA | 数值/NA | COMPLETE/BLOCKED |

最后给出 4fold-macro、逐 fold 增益、最坏折退化、按 source dataset 风险与 horizon 切片。**不要使用 N3 旧的 1.827311% 作为本轮 R0。**

### 7.3 预注册 P1 是否进入 P2 的门槛

设 `gain_i = MAPE(R0)_i − MAPE(Ri)_i`（单位 percentage point），正值为候选更好。**Mamba family 至少一个 R1/R2/R3 同时满足以下条件才授权 P2：**

- C1：四折宏平均 `gain >= −0.05 pp`（即允许最多落后 Transformer 0.05 个百分点）；
- C2：至少 **2/4 个 folds gain > 0**；
- C3：任一折相对 R0 的回退 `candidate-R0` 不超过 `+0.20 pp`；
- C4：输入、优化、同源初始化、mask、参数统计与 target sealing 审计全部 PASS；
- C5：没有通过增加训练 epoch、额外二阶段 restart、目标域选择信息实现差距缩小。

满足全部则 `M0_P1_PASS_TO_P2`，只选 **四折平均增益最大的一款 Mamba** 进入确认，若并列按模型较简单、参数较少顺序锁定；选择发生在 P1 source-validation，保留所有探索记录，不能称为无偏测试。**如全部 FAIL，立即停止 P2 并写 `M0_STOP_AFTER_P1`**；可以基于原始 failure diagnostics 讨论下一科研假设，但不得继续临时调参救分。

上述门槛是研究资源分配标准，不是显著性检验，不表示通过即具有论文创新性。

## 8. P2 — 三种子确认（仅 P1 PASS 时执行）

- 对 P1 锁定的 **一款** Mamba candidate + R0，补 seeds `42,3407`；复用经身份审计通过的 seed2024。若旧 T1 的 R0 三种子证据同协议且完整，可复用；否则 R0 同 runner 必须配对重训。
- 对 `4 folds × 3 seeds = 12` 个配对单元报告 `R0 - Mamba`，每个 seed 的四折均值、每折跨 seed 均值、12 单元胜出数、source-domain risk 分布、早/中/远期 horizon 切片。
- 不因 P2 失败增加更多种子或修改模型；尤其不能使用 outer target test 做任何探索性解释。

**P2 决策：**

1. `M0_MAMBA_PROMOTABLE_FOR_M1`：三种子 macro gain `>=0`，至少 `2/3` seed 均值为正，至少 `3/4` fold 的三种子均值为正，且没有任一 fold 出现超过 `0.15 pp` 的平均回退；资源指标可辅助，不可替代准确率门槛。注意这只是“进入机制开发的候选”，不是已证明创新。
2. `M0_MAMBA_NEAR_PARITY_DIAGNOSTIC_ONLY`：三种子 macro gain 在 `[−0.05,0)` pp，且无严重折级负迁移，可保留 Mamba 作为研究比较对象，但 **不自动授权下一代复杂架构**，需先说明独特误差结构/状态记忆诊断的独立价值。
3. `M0_MAMBA_UNSUPPORTED`：其他情况。停止，不再以“模型不够大/继续堆结构”为由扩大实验。

这些研究筛选阈值必须预先写入 config lock，任何事后修改均另立版本，旧结果不得重新命名为确认性成功。

## 9. 允许的诊断（不能偷看外层测试，不能再训练调参）

在 source-validation selected state 上做：

- (a) `FIRST_25` / `FIRST_50` / `LAST_25` / `LAST_50` / `FULL_100` 前缀信息遮挡或截取诊断，仅作 inference perturbation；需区分真实变长预测任务与“已训练 K=100 模型在被遮挡输入上的行为”，不能把二者混淆。必须保持 SOH100 anchor 的原始可观测性，只改变 history evidence，明确遮挡范围和位置 embedding/mask 处理。
- (b) 保留 N3R 的 reverse/shuffle 内容诊断，但 **不得修改 SOH anchor、query 或 target**；分别记录是否有位置编码、处理的是 content 还是 position；结果只说明敏感性，不推断电化学物理机制。
- (c) 未来 50/100/200/400 cycles 与 available long-horizon MAPE，分桶样本数、覆盖率和 missingness；防止样本生存长度不同导致误导性平均。
- (d) 残差误差按 validation source domain 分组，以及近期 SOH 斜率（只计算可观测前缀）与 **绝对误差** 的关联。该关联仅作描述性诊断，不能拿来事后调整 Mamba 参数或假定趋势就是失败原因。
- (e) Mamba 有效 hidden-state 与 pooled representation 的大小、范数、残差变化、有效/无效 token 敏感性；**不声称所学向量就是实际 SEI/LLI/LAM/knee**。

用于图表的 validation predictions 应只存储必要抽样与指标，不留容易被意外误用的全数据包；至少生成独立的折级 gain 图、horizon MAPE 对比图、时间/显存对比图。图仅绘 source-validation；不含 target test。

## 10. 输出路径、命令与完成标准

建议新建以下文件，名称允许等价但要清晰且能够直接运行：

```text
configs/M0_ANCHORED_MAMBA2_LOCK.json
src/models/m0_anchored_mamba2/{__init__.py,model.py}
scripts/run_m0_anchored_mamba2.py
scripts/audit_m0_anchored_mamba2.py
scripts/plot_m0_anchored_mamba2.py
tests/test_m0_anchored_mamba2.py
audit/M0_GIT_PROVENANCE.md
audit/M0_EVIDENCE_LINEAGE.md
audit/M0_DATA_LINEAGE.json
audit/M0_ARCHITECTURE_AUDIT.json
audit/M0_CAPACITY_CANDIDATE_GRID.json
audit/M0_PROTOCOL_AUDIT.json
results/m0_anchored_mamba2/<variant>/<fold>/seed<seed>/{run_manifest.json,training_history.csv,validation_metrics.json,validation_per_battery.csv,COMPLETE.json}
results/m0_anchored_mamba2/{P1_SUMMARY.csv,P1_GATE.json,P2_SUMMARY.csv,P2_GATE.json,final_decision.json}
report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md
report/figures/m0_anchored_mamba2/*
```

脚本至少支持：

```bash
# 仅结构/数据防泄漏、模型前向/反向/官方依赖审计
python scripts/run_m0_anchored_mamba2.py --preflight

# 严格区别正式与冒烟目录
python scripts/run_m0_anchored_mamba2.py --smoke

# 运行四折、seed2024 的全部锁定候选；断点续跑
python scripts/run_m0_anchored_mamba2.py --stage p1 --resume

# 仅在 P1_GATE.json 中明确 PASS 后才允许；默认不直接继续至 outer test
python scripts/run_m0_anchored_mamba2.py --stage p2 --resume

# 无训练的审计与汇总；必须核验 COMPLETE marker 和每个 manifest
python scripts/audit_m0_anchored_mamba2.py --aggregate-only

# 只画已完成验证集结果
python scripts/plot_m0_anchored_mamba2.py
```

若使用 Windows / Linux 路径，以当前环境实际路径为准；实现跨平台 `pathlib`，不要把旧报告中的 `D:\\develop` 路径硬编码。代码资源尽量只记录轻量 JSON/CSV/PNG；checkpoint 如为 resume 必需可保存在非 Git 大文件目录并记 SHA，但不得把超大权重、原始数据、缓存 `.pt` 提交 Git。审计应区分已保留的模型权重与仅存在的历史日志。

最终必须：

1. 实际执行 `pytest` 或当前环境可用的等价单元测试，列出 PASS/FAIL/SKIP 数目，并给出错误位置；没有实际运行不得写 PASS。
2. 提交至少一个 Git commit 到新实验分支，更新且仅更新 M0 相关的源码、配置、必要结果与文档；禁止修改旧实验 baseline 配置/结果；如果执行环境不能 Git push，应告知远端尚未同步，不得声称已同步。
3. 按 `PLAN / EXECUTED / DONE` 三段汇报：`PLAN` 列出决定与预算；`EXECUTED` 列出真实命令/完成单元及证据路径；`DONE` 仅在 P1 全部必要 cell 和审计完成后使用。P2 不通过/未授权需要 `P2_NOT_RUN_*` 原因。
4. 在 `report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md` 中按下面问题给出明确答案，证据不足填写 **UNKNOWN / NOT_RUN**：
   - 是否完整复现了真正强锚定 R0？若否差异在哪里？
   - R1 的 K=100 MAPE、对 R0 差值、胜出 fold 数与最坏回退？
   - R2 显式位置嵌入是否提供独立增益？
   - R3 是否实现 ≤5% active parameter matching；匹配后结论变了吗？
   - 同一结构/训练预算下 Mamba 相比 Transformer 的时间、吞吐、显存如何？
   - 过去 N3R 的失败，在强锚点坐标下是否仍存在？能否明确区分“坐标导致的改变”和“仅优化随机性导致的改变”？
   - 是否满足 P1→P2 的预注册条件？三种子是否全部完成？最终决策是哪一种？
   - 是否发现足以支持 M1 “退化条件化记忆更新”的 **前缀信息/状态更新特定失败模式**？若没有，应如何停止/转向？
   - 所有结论明确说明是 `source-validation development evidence`，不是新的 `outer LODO`。
5. 报告应有「优势」「劣势（风险）」「泄漏边界」「不能主张的结论」和「下一阶段 Go/No-Go」。**不要只给最优均值，必须保留负向 folds 和所有失败模型。**

## 11. 明确禁止的失败模式

- 禁止再拿 `N3-H0=1.827311%` 与 `T1 true-anchor Mamba` 直接比较；二者 decoder 坐标不同。
- 禁止将不同 seed/split/训练预算的 `N4R restart=1.685114%` 或 `N13=1.689896%` 当成 M0 主基线。
- 禁止把原生 Mamba 与参数明显更多的 Transformer 称作 **strict parameter matched**；仅可称 **same-input/same-head/same-optimizer comparison**，容量问题必须单独报告。
- 禁止通过查看 target-test 数据或 Na/Zn 数据选择模型、修改参数或解释失败原因。
- 禁止因为显存空闲就并行 6 个 GPU 训练而导致 CPU/data loading 竞争；先用一个 fold benchmark 找出 CPU、GPU、I/O 限制，再选择能被稳定审计的并发数。
- 禁止把验证集 repeated folds/seeds 当作彼此独立的随机电池做显著性结论。
- 禁止报告“所有 Mamba 都比 Transformer 差/好”或“Mamba 已学到电化学退化动力学”等超出此协议的结论。
- 禁止先交一份空的报告并说“实验已经完成”；完成标记必须由真实训练与审计程序生成，显示每个 fit 的实际时间、epoch、loss、预测误差和来源 hash。

**完成判定：** `P0 PASS + P1 ALL REQUIRED FITS COMPLETE + P1 RESULT/AUDIT REPORT + (P2 PASS AND EXECUTED 或 P2明确STOP/SKIP)`。完成后向用户交付完整可审计实验包，给出下一阶段是否值得研究 Degradation-Conditioned Mamba 的真实证据和结论。绝不为追求创新而人为调整停止准则。
