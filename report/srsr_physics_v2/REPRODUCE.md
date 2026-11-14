# V2复核与启动说明

## 公共源码身份

本轮代码由指定V1基点、新V2包及登记工程修复构成。原V1历史模块保留原字节。训练执行锁绑定119份Python源码、SPEC、14份source scaler清单和18份完整未训练初始化。诊断补充锁另绑定控制器、独立分析与机制代码。

先在一个空目录重建源码，可使用当前Python的标准库执行。

```bash
python scripts/srsr_physics_v2/reconstruct_runtime.py \
  --repository /path/to/PCSA \
  --destination /path/to/empty-runtime \
  --code-only
```

`REGISTERED_CODE_VERIFIED_PRIVATE_INPUTS_NOT_BOUND`表示注册源码SHA通过。该状态尚未认证真实数据、私有权重或训练复现。实际代码核验已通过119个注册文件与补充锁中的5个辅助模块。

## 真实私有工件

完整绑定需要显式提供以下内容。

- V1父任务的私有binding、原runtime、private数据目录、原物理前缀归档及聚合结果目录。
- 冻结原折数据根目录，保留`.cache/viq_only_10lodo_v1/data/folds`中的原NPZ、证书、scaler和roles。
- V2私有目录，含薄`PREFIX_FEATURES_V2.npz`、14份数据清单及完整训练/预测工件。
- 18份V2注册完整初始化和3份原PM16未训练初始化。
- V2的聚合结果目录，用于读取已有完成标记与封存记录。

这些工件包含私有数据或权重，公共仓库仅提供身份摘要。完整绑定命令如下，所有路径均由工件持有人显式填写。

```bash
python scripts/srsr_physics_v2/reconstruct_runtime.py \
  --repository /path/to/PCSA \
  --destination /path/to/empty-runtime \
  --parent-binding /path/to/v1/runtime/BINDING_PRIVATE.json \
  --parent-private-root /path/to/v1/private \
  --parent-runtime-root /path/to/v1/runtime \
  --parent-public-root /path/to/v1/results \
  --parent-prefix-features /path/to/v1/PREFIX_FEATURES.npz \
  --original-data-root /path/to/original-fold-data-root \
  --private-root /path/to/v2/private \
  --initializations /path/to/v2/runtime/registered_initializations \
  --pm16-initializers /path/to/original-PM16-initializers \
  --public-root /path/to/v2/results
```

该命令复制源码与初始化、核验哈希并在新runtime生成私有绑定，优化器更新0。原PM16初始化目录包含`PM16_seed2024.pt`、`PM16_seed31415.pt`和`PM16_seed1234.pt`。重建器保持原manifest和锁原字节，仅将私有路径绑定写到新目录。

`--parent-public-root`为完整绑定的必填参数，映射父任务的聚合结果目录。重建器核验该目录、父`FINAL_SUMMARY.json`的存在，以及父source认证和source封存摘要的登记SHA。父target摘要内容在绑定阶段保持未读取。生成的父私有binding同时保存该显式路径，供后续授权复算使用。

## 登记执行入口

在重建runtime中执行以下命令。

```bash
python -m scripts.srsr_physics_v2.study \
  --binding BINDING_PRIVATE.json --spec SPEC.json
```

已有`FINAL_SUMMARY.json`且状态为DONE时入口返回已完成。续跑应指向原本轮私有目录和结果目录，按同一执行锁恢复。避免同时启动两个study控制器。

实际正式训练使用Linux、PyTorch 2.9.1、CUDA12.8和A6000环境。CPU特征提取使用登记的Windows/NumPy/SciPy环境及冻结缓存。不同环境下的源码身份验证、前向数值兼容和训练随机性属于各自需要验证的结论。

## 独立数组复算

源码快照包含独立NumPy评分器。对已授权的本地预测归档与对应fit或evaluation receipt，可执行以下命令。

```bash
python -m scripts.srsr_physics_v1.independent_replay \
  --archive /private/prediction.npz \
  --receipt /private/corresponding-receipt.json \
  --output /private/replay-report.json
```

该操作读取提供的预测、合法标签和mask，执行0模型前向、0优化更新。target归档应在本轮source封存后使用。逐电池行可用私有输出选项单独保存，公共报告采用脱敏聚合。

## 数据与公开导出

P0真实复算覆盖576份trace与23份供应PKL，原始PKL整容器物化和剩余553份本轮未重新解码的范围已记录。ICA/DVA失败按availability处理，G3全缺保持原样。严格物理100圈的身份尚未闭环。

公开诊断保留误差、支持数、λτ及有符号局部核统计。绝对SOH标签/预测水平和逐电池预测保存在私有工件，公开字段排除修订在P2实际执行前单独封存。原P0、GPU验收与训练锁均保留。
