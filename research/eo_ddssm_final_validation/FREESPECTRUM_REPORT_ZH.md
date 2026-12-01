# FreeSpectrum 消融报告

## 状态

本报告只关闭了实现前检，尚未完成四个正式训练单元。服务器 GPU 的 SSH 认证失败，因此没有产生训练曲线、checkpoint、谱动态或预测指标。对应 CSV 以 `NOT_RUN_SERVER_AUTH_BLOCKED` 标记，不能作为零结果解读。

本地已生成 `FREESPECTRUM_SOURCE_LOCK.json`。该锁在不读取目标角色的条件下核验了 4 个 ISU_ILCC/MATR、双种子 FixedSpectrum Route-10 控制单元的完整 artifact 和 SHA，`target_reads=0`。它只封存训练输入与控制引用，不能替代服务器上的 FreeSpectrum 训练。

## 已验证事实

| 检查 | 结果 |
|---|---:|
| FixedSpectrum 参数量 | 101459 |
| FreeSpectrum 参数量 | 101463 |
| 公共初始状态最大差 | 0 |
| 初始前向 queries 最大差 | 1.77e-8 |
| 有序正谱 | PASS |
| `spectrum_delta` 梯度范数 | 1.41e-9，有限且非零 |

上述检查使用 ISU_ILCC 的已认证 source-validation cache，未读取目标角色。结果记录于 `FREESPECTRUM_PREFLIGHT.csv`。

## 解释边界

FreeSpectrum 的参数化是共享的有序正增量谱。它保留旧 `fick_r` buffer，因此固定 checkpoint 的状态键仍可审计。前向初始等价和非零梯度只证明消融实现可区分且可训练，不能支持固定谱优于可学习谱的科学结论。

## 优势与风险

- 优势：新增参数只有四个，初始函数与 FixedSpectrum 在数值容差内一致，谱始终为正且严格有序，梯度路径已在真实 source cache 上通过。
- 风险：服务器训练尚未执行，无法判断谱是否实际移动、是否被 `tau` 或其他参数补偿，也无法判断对源域或目标域性能的影响。

## 后续封存条件

服务器恢复后，先执行 `free_spectrum_runner.py lock`，再运行四个 source-only unit。所有 unit 完成 source selection 和 SHA 封存后，才允许联合目标评价。训练期间每 100 步必须记录 `mu`、`r`、梯度范数、更新量、tau、源验证指标和 Anchor–Change 指标。
