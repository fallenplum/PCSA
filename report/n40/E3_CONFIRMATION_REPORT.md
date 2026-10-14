# N40-E3：三种子与 HUST/CALCE 内部域扩展验证

## 结论

在六个 source-internal 任务、三个种子上，N40 静态双分支 E3 的等域宏平均 MAPE 为 **3.2425%**。SADT、N39 D1R、N39 D3R（增强 MLP D3）分别为 **3.4215%、3.3697%、3.3164%**。E3 相对三者的平均绝对改善分别为 **0.1790、0.1272、0.0738 个百分点**。

结果有正向信号，但不是所有域/种子都获益：E3 对 SADT 的六个域均值均为正向，对 D1R 为4/6、对 D3R 为5/6；三个种子宏平均中，E3 对每个对照均为2/3种子正向。尤其在新增 HUST 域，E3 比 D1R 和 SADT 好，却比 D3R 差；在原四域均值上，E3 仍比 D1R 差0.0211个百分点。

**结论限定为：E3 值得继续做容量匹配确认，现有结果尚不足以证明它稳定优于 N39 最强增强 MLP，也不足以直接宣布为正式最终模型。** CALCE 只有5个 holdout 电池，其域均值仅作描述。

## 协议

- 架构任务仍为 BatteryLife 的 RAW V/I/Q + SOH 输入、K=100、完整未来 SOH 轨迹、SOH100 anchor、LODO fold 内 source-internal holdout、原训练 loss 与 decoded full-future MAPE。
- 固定六项任务：`outer_HUST/inner_ISU_ILCC`、`outer_ISU_ILCC/inner_MATR`、`outer_RWTH/inner_Stanford_2`、`outer_MATR/inner_Tongji`、`outer_MATR/inner_HUST`、`outer_UL_PUR/inner_CALCE`。新增 HUST 有44块，CALCE有5块。
- Cells：SADT（N40 E0）、N39 D1R（N40 E1）、N39 D3R/增强 MLP D3（N40 E2）及 N40 静态双分支 E3。
- 种子：42、2024、3407。完整矩阵72个 cell-task-seed 组合；其中原四个任务的 seed 2024 之16项直接引用已完成 N40 screening manifest，其余56项重新训练。复用项保留原 manifest 路径和 SHA，不重复计为新 fit。
- source validation 继续负责 checkpoint 选择；inner 域只在 selected checkpoint 后评价一次。没有使用 outer test 结果。训练超参、source split、样本顺序生成规则见 [`N40_E3_CONFIRMATION_LOCK.json`](../../configs/N40_E3_CONFIRMATION_LOCK.json)。

**验证边界：** 原四任务已用于 N40 E3 首轮筛选；这次的 seed 42/3407 是新优化种子，但并非新的目标电池。因此它们是多种子复验，不是独立外部确认。HUST/CALCE 是新增 holdout 域任务。seed 2024 原四任务完全复用，未重复训练。

## 六域结果

单位为完整未来轨迹 MAPE（%）；均值和标准差按三个 seed 汇总，标准差为样本标准差。每个域先对该域电池取原协议宏平均；跨域汇总对六个域等权，不按 battery count 加权。

| 内部域 | 电池数 | SADT | N39 D1R | N39 D3R（增强 MLP） | N40 E3 |
|---|---:|---:|---:|---:|---:|
| ISU_ILCC | 142 | 4.1194 ± 0.0323 | **3.9684 ± 0.0386** | 4.0995 ± 0.0708 | 4.0658 ± 0.1474 |
| MATR | 103 | 2.7172 ± 0.0429 | 2.6581 ± 0.0254 | 2.7190 ± 0.0115 | **2.6116 ± 0.0520** |
| Stanford_2 | 101 | 5.0804 ± 0.2602 | **4.8086 ± 0.1651** | 5.3201 ± 0.8080 | 4.9104 ± 0.6173 |
| Tongji | 69 | 0.8087 ± 0.0434 | 0.8530 ± 0.0298 | 0.8054 ± 0.0681 | **0.7844 ± 0.1148** |
| **新增 HUST** | **44** | 5.6530 ± 0.6519 | 5.8028 ± 0.3645 | **4.7172 ± 0.2271** | 5.0000 ± 0.3163 |
| **新增 CALCE** | **5** | 2.1502 ± 0.0898 | 2.1275 ± 0.1297 | 2.2369 ± 0.2056 | **2.0830 ± 0.0909** |
| **六域等权平均** | — | 3.4215 | 3.3697 | 3.3164 | **3.2425** |

加粗仅标出每个内部域的三种子均值最低项，不代表统计显著。完整 seed 逐项分数见 [`DOMAIN_SUMMARY.csv`](../../results/n40_confirmation/DOMAIN_SUMMARY.csv)，所有72个 cell-task-seed 记录见 [`DOMAIN_SEED_RESULTS.csv`](../../results/n40_confirmation/DOMAIN_SEED_RESULTS.csv)。

## 配对差异与种子稳定性

改善定义为“对照 MAPE − E3 MAPE”，正值代表 E3 较好。

| 对照 | 18个配对项平均改善 | 正向域均值 | 正向 seed 宏平均 | 原四域改善 | 新 HUST 改善 | 新 CALCE 改善 |
|---|---:|---:|---:|---:|---:|---:|
| SADT | +0.1790 pp | 6/6 | 2/3 | +0.0884 pp | +0.6530 pp | +0.0672 pp |
| N39 D1R | +0.1272 pp | 4/6 | 2/3 | **−0.0211 pp** | +0.8028 pp | +0.0444 pp |
| N39 D3R（增强 MLP） | +0.0738 pp | 5/6 | 2/3 | +0.1430 pp | **−0.2828 pp** | +0.1539 pp |

三个 seed 的六域等权宏平均如下：

| Seed | SADT | N39 D1R | N39 D3R | N40 E3 |
|---:|---:|---:|---:|---:|
| 42 | 3.5486 | **3.3047** | 3.4249 | 3.3605 |
| 2024 | 3.4412 | 3.3442 | 3.2990 | **3.0736** |
| 3407 | 3.2746 | 3.4602 | **3.2253** | 3.2935 |

因此，E3 的全矩阵平均虽然最低，但 seed 3407 的 E3 未胜过 SADT 或 D3R，seed 42 未胜过 D1R。没有用种子均值掩盖这些反例。这里的18个配对值来自6个域×3个 seed；它们存在域内相关性，不据此报告独立样本显著性检验或置信区间。

## CALCE 逐电池结果

下面为每个 CALCE 电池三个 seed 的 MAPE 均值（%）。原始 seed 级数值保存在 [`CALCE_BATTERY_RESULTS.csv`](../../results/n40_confirmation/CALCE_BATTERY_RESULTS.csv)。

| CALCE 电池 | SADT | N39 D1R | N39 D3R | N40 E3 |
|---|---:|---:|---:|---:|
| CALCE_CS2_33 | 2.183 | 2.038 | 2.223 | **2.015** |
| CALCE_CS2_34 | 1.729 | 1.771 | 1.890 | **1.704** |
| CALCE_CX2_16 | 2.980 | 3.048 | 3.312 | **2.802** |
| CALCE_CX2_33 | 2.092 | 2.099 | 2.134 | 2.104 |
| CALCE_CX2_35 | 1.767 | **1.681** | 1.626 | 1.790 |

E3 在5块中的3块最低，另两块分别由 D1R 和 D3R 最低。仅5块且来自单一内部任务，不能据此断言 CALCE 域级泛化稳定。

## 参数与耗时

| 模型 | 总参数 | Active 参数 | 新训练 fit 平均时间 | 平均 epoch 数 |
|---|---:|---:|---:|---:|
| SADT | 807,652 | 690,784 | 10.64 s | 36.0 |
| N39 D1R | 967,301 | 850,433 | 13.54 s | 35.4 |
| N39 D3R | 967,127 | 850,259 | 9.55 s | 28.6 |
| N40 E3 | 1,127,456 | 1,010,588 | 14.95 s | 34.6 |

每个模型14个新 fit；耗时不含复用的16个 seed2024 旧 fit。E3 比两个 N39 decoder 多约16.0万 active 参数（约18.8%），也比 SADT 多约46.4%。所以本轮虽然有 D1R、D3R 作架构参照，**仍不能排除 E3 的容量增量解释**。N40 首轮的参数匹配单分支 E5 在原四域单种子下表现较差（3.3258%），但它没有在这次六域三种子矩阵中复验，不能代替本轮严格容量控制。最大已记录显存约206.7 MiB；逐 fit 数据见 [`FIT_RESOURCE_SUMMARY.csv`](../../results/n40_confirmation/FIT_RESOURCE_SUMMARY.csv)。

## 完整性与复现

- 训练代码和5份 fold corpus 按确认锁逐 SHA 检查；所有72个 run 的 selected checkpoint 均在本机存在并核对SHA。
- 56个新训练核对了576个 run artifact 哈希、selected checkpoint、source split audit、训练历史中 best epoch 与 source-validation MAPE；配对训练顺序哈希无冲突。
- 16个复用项核对原 N40 manifest、原 run artifact SHA 和 selected checkpoint；没有修改 N40 首轮文件。
- outer test 评价数为0。BatteryLife 原始文件、corpus cache 和 checkpoint 权重不纳入 Git。
- 本轮不是六个正式 Baseline 的 full LODO 重跑，也不改变已有六 Baseline 记录。

复跑先执行：

```powershell
python scripts/run_n40_confirmation.py --preflight
```

再执行完整矩阵：

```powershell
python scripts/run_n40_confirmation.py --seeds 42 2024 3407 --cells SADT N39_D1R N39_D3R N40_E3
python scripts/finalize_n40_confirmation.py
```

`.cache/n40_states/confirmation/` 保存本次本地 selected state；锁和原始文件位置见 `configs/N40_E3_CONFIRMATION_LOCK.json`。Git 分支只包含代码、锁、逐 seed / 逐 battery 结果与报告，不提交权重和数据缓存。

## 下一步判断

E3 在六域宏平均优于三项对照，但相对 D3R 的优势只有0.0738 pp，且仅2/3种子宏平均为正；对 D1R 的原四域平均略差，整体优势依赖新增 HUST/CALCE，特别是 HUST 相对 D1R 的差异。**建议下一步先在同一六域、三种子矩阵加入参数量匹配的 E3 单分支/受限 correction 对照，或复验 N40 E5；之后再考虑完整 LODO。** 目前不建议将 E3 作为已经确认的 final architecture。
