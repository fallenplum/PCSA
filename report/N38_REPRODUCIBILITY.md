# N38 复现说明

## 已完成实验与外部数据

N38已实际完成24个GPU forecasting fit：4任务×seed2024×A0/A1/A2/A3=16；一轮A2R/A3R修正=8。不是只提供设计方案。正式输出在results/n38；本机selected weights在.cache/n38_states，未上传原始数据或大模型文件。每run保留checkpoint hash、selected model state hash、逐电池MAPE、训练历史及训练顺序。

外部输入是前阶段同版本的BatteryLife canonical fold cache：HUST.npz、ISU_ILCC.npz、RWTH.npz、MATR.npz。当前电脑可使用D:/develop/patchtst/battery_ai/_n36_change_context_worktree/cache/fold_corpora，也可使用本N38 worktree的cache/fold_corpora。文件版本SHA和原source-train/val/inner合同写在configs/N38_MULTISCALE_ENCODER_LOCK.json。原BatteryLife→canonical→fold数据构造代码全部随父版本保留；新架构没有重新生成或筛选数据。

若移到新机器，需要先取得相同外部数据缓存；数据没有被Git代码替代。重新序列化NPZ可能因ZIP元信息改变文件hash，不能绕过版本检查冒称exact replay；需要取得同一归档或另行核对其数组版本。跨PyTorch/CUDA/硬件版本不保证选中权重逐bit一致，环境记录在原lock的environment字段。

## 不改变冻结配置的复现入口

使用原tslib环境。在新的clone或当前worktree执行：

```powershell
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
D:/Anaconda/envs/tslib/python.exe -X utf8 scripts/reproduce_n38.py --fold-cache-dir D:/develop/patchtst/battery_ai/_n36_change_context_worktree/cache/fold_corpora
D:/Anaconda/envs/tslib/python.exe -X utf8 scripts/reproduce_n38.py --fold-cache-dir D:/develop/patchtst/battery_ai/_n36_change_context_worktree/cache/fold_corpora --stage screen --fit
D:/Anaconda/envs/tslib/python.exe -X utf8 scripts/reproduce_n38.py --fold-cache-dir D:/develop/patchtst/battery_ai/_n36_change_context_worktree/cache/fold_corpora --stage revision --fit
```

第一条仅核对和准备已有fold数组，不拟合。后两条明确重新训练；输出隔离至results/n38_reproduction，checkpoint stage也隔离，不覆盖已交付的N38结果。当前电脑直接使用原环境；新环境还需要父仓库既有训练依赖。新代码本身使用PyTorch/NumPy以及原数据与评价helper，没有新增专有算子或额外安装包。

**不要在已有结果上重复运行prepare_n38.py来重新冻结时间戳。**该文件是原实验的首次冻结记录；复现用reproduce_n38.py保持锁文件不变。run_n38.py/run_n38_revision.py默认会复用原输出中已经完成且hash一致的run，不能把复用计为新的拟合。

## 评价和解释

严格使用原encoded SOH，评价前decode=.8+.2encoded，query插值与有效完整未来mask沿用N36。source-validation选checkpoint，inner domain只在选定后最终评价，不使用outer test选模型。四任务均为既有source-internal开发；平均MAPE约3.195%的A0不是旧10-fold论文主表1.827%的同一统计量，禁止跨协议排序。

结构修正前，初始化一致性比较曾因baseline在no_grad、revision在grad模式下触发不同CPU attention路径而出现1.19e-7差；冻结前统一了推理模式，两cell均逐元素相同。该修复在任何revision fit之前完成，没有放宽误差阈值。没有forecasting训练失败或缺失run。

最终停止扩展规则、逐域负结果与成本见N38_MAIN_REPORT.md、results/n38/FINAL_DECISION.json及CELL_RESOURCE_SUMMARY.csv。多种子、更多域与新六baseline主表没有运行，不得从配置中的候选计划推断已经完成。
