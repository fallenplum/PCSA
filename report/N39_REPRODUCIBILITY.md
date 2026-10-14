# N39 复现说明

## 1. 代码与数据依赖

分支：`codex/n39-joint-trajectory-decoder`；父版本为PCSA N38 `0e68f5b09b566746fa3e5cf7047a4959acf293af`。
初轮训练前版本 `01efe13ed6a4e202b46ed00b421bf49c7e6b7b4f`；唯一修正训练前版本 `23bbe9685cb23befb616dd06ebc24b1898767f20`；
种子/域确认训练前版本 `30edb070697971d69d2c666041a703485ae18e41`。

当前机器使用 `D:\Anaconda\envs\tslib\python.exe`，PyTorch/CUDA/GPU信息在初轮配置锁中。
接收方需要已有的**同版本 BatteryLife fold corpora**，文件为 `HUST.npz`、`ISU_ILCC.npz`、`MATR.npz`、`RWTH.npz`；
扩展确认还需要 `UL_PUR.npz`。每个文件必须匹配配置锁的SHA-256，不重新预处理、筛选或修改输入。
数据没有打包进Git，也不能从模型结果文件恢复原始训练数据。

推荐在保持仓库文件字节的环境下检出（`core.autocrlf=false`）。N39文件通过`.gitattributes -text`保留字节，用于冻结代码hash核对。
不同PyTorch/CUDA/GPU不承诺逐bit相同；本轮同环境下四个seed2024 D0的指标及selected state与N38精确相同。

## 2. 复现入口

下列命令在仓库根目录执行，`<fold_cache_dir>`替换为上述归档所在目录。默认不训练，只检查代码/缓存是否可用：

```powershell
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage screen
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage revision
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage confirmation
```

实际训练必须提供`--fit`：

```powershell
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage screen --fit
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage revision --fit
python -X utf8 scripts/reproduce_n39.py --fold-cache-dir <fold_cache_dir> --stage confirmation --fit
```

复现结果写到`results/n39_reproduction`，checkpoint stage使用`reproduction_`前缀，避免覆盖已发布N39结果。
confirmation按已归档的固定cells和实际执行schedule复现：原四task只补42、3407，2024在screen/revision阶段已完成；
若本轮执行了额外域，按三个seed复现额外域。不是根据复现过程的新结果重新选择架构。
不要再次运行`prepare_n39*.py`改写已冻结的配置；这些脚本保留用于复核首次构建过程。

## 3. 训练协议

原AdamW lr3e-4、wd1e-4、batch32、最多40epochs、patience10、clip1、workers0。
原CUDA autocast fp16 forward与fp32 query masked MSE；source-validation的原decoded full-future dataset-macro MAPE选择checkpoint。
源内unseen domain仅评价该selected checkpoint一次；outer target不进入训练、选模或筛选。
Encoder与四层Transformer保持结构和共同初始权重，仍参与端到端训练。各Decoder的dropout/非线性路径不同，
相同DataLoader顺序和初始化并不意味着不同网络拥有完全相同的后续梯度或随机数消费。
active参数按具有gradient tensor的命名参数统计；nonzero-gradient参数按其tensor含非零梯度统计，
不表示每一个标量权重在稀疏future监督下都获得了非零梯度。

预测128个既有固定future queries，原函数插值到5000，主MAPE对所有有效future位置100:计分。
target和prediction都先解码为`SOH=.8+.2*encoded`；新horizon分层仅用于描述，不参与选模或修改主任务。
正式指标原本还包含`real SOH>.01`的有效性门槛。最初新增辅助horizon遗漏此条件，已用原`n1.metric_rows`修正，
训练、选模与主MAPE均不受影响。`n39_common.py`保留首次训练时的冻结代码，原run的新增horizon列标记为历史错误计算；
当前权威horizon为`results/n39/HORIZON_RESULTS.csv`及`corrected_horizons/`，错误汇总单独保存为`HORIZON_RESULTS_INVALID_SUPPLEMENTAL.csv`。
复现入口已使用`n39_corrected_metrics.py`，实际重跑产生的horizon列按原协议正确计算。
修正过程只是固定selected权重的补充推理，没有新训练/选模；验证了80个模型的正式source-validation及inner MAPE精确不变。
避免直接重新运行冻结的`summarize_n39.py`覆盖权威horizon；`finalize_n39.py`和交付检查会核对修正hash并拒绝使用被覆盖的错误汇总。
本地完整artifact的安全报告刷新入口为`python -X utf8 scripts/refresh_n39_report.py`，它会保持校验过的修正horizon快照。

## 4. 可追溯artifact

每个run：`manifest.json`、`training_history.csv`、`training_order_hashes.csv`、source-validation和inner指标、
逐battery CSV、module gradient norms、selected decoder diagnostics。
manifest记录锁文件hash、源代码hash、split/stats/corpus hash、初始共享encoder/history hash、selected full-model state hash及checkpoint文件hash。
完成以`status=COMPLETE`和artifact hash为准，checkpoint或日志本身不是完成证明。

正式selected权重只在本地`.cache/n39_states`保留，未推送大权重文件；所有临时resume在对应fit完成后删除。
普通stdout/stderr日志整理为`results/n39/*_TRAINING_LOG.txt`和`*_STDERR_LOG.txt`随结果推送。
标准stderr中的Windows PyTorch无flash-attention提示不等于训练失败；是否失败以manifest/成功退出与完成artifact判断。

## 5. 本轮执行边界

实际fit数量、epochs和训练时间见`results/n39/EXECUTION_RECORD.json`，完成检查见`DELIVERY_CHECK.json`。
复现readiness检查只证明代码和归档可用，不证明另一个环境已经完成了训练。
本轮没有重新训练六Baseline，没有评outer test，没有产生新的完整LODO主表。
所有负结果保留；最多一轮结构修改，其余扩展只改变预先规定的seed和source-internal task。
