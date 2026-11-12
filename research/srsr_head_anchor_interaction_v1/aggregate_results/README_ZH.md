# Target backend 一致性重放

本工程核验使用同一份 source-selected 权重、同一份 target pack 与原 microbatch 8，统一恢复 source 训练的后端设置，生成独立 strict 预测。覆盖本轮全部176个新增单元，处理顺序与预测差异、指标方向无关。严格副本与逐数组等价记录均保留为私有工件。

## 配置来源

| 路径 | matmul TF32 | cuDNN TF32 | cuDNN deterministic | benchmark | CPU线程 |
|---|---|---|---|---|---|
| 本轮 source 训练及其同进程 replay | false | false | true | false | 2 |
| 一次检查的新 target 入口进程观测 | false | true | false | false | 进程观测另存私有记录 |
| 本次统一 strict replay | false | false | true | false | 2 |

`train._fit` 在恢复已有 fit 的早退分支之前设置 source flags。`worker.main` 的 source 分支先执行 fit，再在同一进程调用 source replay。独立 target 分支直接调用 evaluate，入口没有相应的显式配置。新 target 表中的值来自一次实际入口检查，历史每个进程的启动 flags 没有完整日志。

旧 Flow 及扩展种子控制的 `load_selected` 显式调用 `viq10lodo.evaluate.math_flags`。旧 SR-111 Query 的 `eval_one` 也在恢复模型前调用该函数。具体相对代码路径、文件SHA及行号见 `BACKEND_CODE_EVIDENCE.json`。

后端设置差异本身不能证明已保存预测数值错误。完整176单元的结论应来自固定模型、固定输入下的 queries、learned anchor、dense prediction 及存在时的 anchor base/delta 逐数组检查。bitwise 检查区分dtype与有符号零，MAE／MAPE等独立复算同时保存。

## 执行身份

policy SHA256 为 `25834740748750cf5eb78ab8dd2230de66add9ce45625cea52d02a85094b48c9`。

| 文件 | 实际执行版本SHA256 | 便携版本SHA256 |
|---|---|---|
| target_backend_replay.py | cab723f9ffccd1f35cc6da724a9764fd302a3ac5653b10057217a735afff15c5 | 569c117004f2671af368c4e84550a852c93dfffc528a5d243dc69572e093c85c |
| backend_replay_manager.py | 2b6de6bdd1509a2fd9f2967d122789310f16b702e8b724037b013ce9c390e41e | a074e2c0e7a5ad9a5c5f2432b2f73168ec27009d9c6e80a069f76d3282987c0a |

便携副本各执行一次替换，将项目私有绝对默认路径改为必须提供的 `PCSA_PROJECT_ROOT`。其余字节保留。`PORTABLE_IDENTITY.json` 记录变换数量与双版本身份。便携脚本具有自己的代码SHA，重新执行会产生相应的新工程记录。

## 使用

依赖现有 Python、NumPy、PyTorch、nvidia-smi，以及项目冻结 scripts、数据与认证权重。先设置授权项目的 `PCSA_PROJECT_ROOT` 环境变量。

```bash
python target_backend_replay.py --name "$REGISTERED_UNIT_NAME"
python backend_replay_manager.py --workers 8 --per-gpu 1 --min-free-mib 2560 --max-attempts 2 --poll-seconds 2
```

manager 对已完成 receipt 验证原target、strict及selected的SHA后恢复进度。每卡默认一个我方推理进程，最多八个，按剩余显存调度，保留有限失败重试。所有操作属于零新增优化器更新的推理核验。

## 解释范围

若全部176单元bitwise等价，原主评分可继续引用，并保留本次副本与等价证据。若出现数值差异，应同时保留原结果与全部统一 strict 结果，统一处理后再比较。该检查覆盖已记录权重、硬件软件环境、输入和推理批次，外推到其他运行环境仍需重新核验。
