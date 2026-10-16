# 恢复目录验证与复现

## 本轮已执行

- 合成测试：`python -B -m unittest -v test_replay_train_labels`，15/15通过，3.296秒，退出码0。覆盖SOC span、初始容量对照、0.825边界、首次越阈后的恢复、列表位置、逆向OLS/截断、外推不强制超过记录长度、无效输入、TRAIN隔离及元数据模式不打开PKL。
- 默认元数据模式：`python -B replay_train_labels.py`，退出码0。9个冻结输入文件SHA256检查通过；HUST47条、MATR102条、ISU144条均找到。真实PKL读取0、模型评分0。
- 元数据模式结果为 `PARTIAL_METADATA_ONLY`，95条外推保留为pending，不冒充重算完成；MATR54条observed精确，ISU49条精确、3条仅差1、92条差异>1。完整95条外推的既有结果另存于 `verified_train_summary.json`。
- 没有重新运行全库审计、293条完整标签重放或任何预测模型训练，没有安装依赖或发布。

## 默认检查命令

在本目录运行，使用现有环境，不安装依赖：

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' -B -m unittest -v test_replay_train_labels
& 'D:/Anaconda/envs/tslib/python.exe' -B './replay_train_labels.py'
```

默认命令只读已有JSON、split源码及输入指纹；不会读取PKL。程序只写stdout/stderr，没有标签输出文件或改标选项。split通过AST解析，不执行原模块；TRAIN缺失/重复或与held-out名单重叠时直接报错。

## 显式完整复现命令

以下命令仅供未来确需重新核验时使用，**本轮未执行**。预计读取239个TRAIN PKL；此前计算耗时231.5秒。pickle文件需保持为本机已审计可信来源。

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' -B './replay_train_labels.py' `
  --data-root 'D:/develop/patchtst/BatteryLife/dataset' `
  --allow-training-pkl-reads --initial-diagnostic
```

程序只读取冻结官方TRAIN身份，检查每个所读文件的冻结size/mtime并在读取后复查。observed分支优先复用已有首次越阈摘要；外推分支读取末20周期所需PKL，ISU额外读取TRAIN PKL以计算Q/Q_first诊断。任何输入指纹或读取统计不一致均失败，不静默更新原成果。

新程序的完整真实数据模式未再次运行；目前已执行的验证是15项合成测试和0-PKL元数据检查。原完整重放结果来自前次已完成诊断，不标成新程序的二次验收。未来如移植数据导致mtime变化，应另建可追溯输入清单，不直接绕过冻结检查。
