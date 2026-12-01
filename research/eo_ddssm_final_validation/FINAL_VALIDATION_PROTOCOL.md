# EO-DDSSM 最终验证协议

本协议承接 `ARCHITECTURE_FREEZE.md`，对应用户提供的《FreeSpectrum 消融 + P3 十域单种子 LODO》合同。

## 实验矩阵

1. FreeSpectrum 与 FixedSpectrum 各覆盖 `ISU_ILCC`、`MATR`，种子为 `2024`、`1234`。FixedSpectrum 复用 P1-B1 已封存 Route-10 checkpoint。FreeSpectrum 新增四个源训练单元。
2. P3 仅使用 `seed=2024`，十个目标域固定为 `CALCE,HUST,ISU_ILCC,MATR,MICH,RWTH,SNL,Stanford_2,Tongji,UL_PUR`。每折留出一个完整目标域，其余九个域用于源训练和源验证。
3. ISU_ILCC 与 MATR 仅在同时满足输入、标签、Mask、query、scaler、结构、配置和 checkpoint SHA 门槛时复用。其他域必须从正式初始化训练。

## 目标访问门

训练、源验证选模和 checkpoint SHA 封存阶段 `target_reads=0`。统一封存后仅进行一次目标角色开启和无优化器更新评价。旧 P1-B1 的 target gate 不计入本轮联合封存。

## 训练合同

FP32、TF32 off、AdamW `lr=3e-4`、`weight_decay=0.01`、effective batch `32`、microbatch `8`、gradient clip `1.0`、最多 `4000` 次成功 optimizer update、每 `100` 步验证，沿用 P1-B1 的 FAIR 初始化、辅助前缀、源验证选模和 mask 归一化规则。

## 评价合同

使用历史认证评分器，分别报告等域 MAPE、全电池 Macro MAPE、Point MAPE、MAE、RMSE、预测距离窗口、Anchor–Change 分解、逐电池配对 Bootstrap 和 baseline 可比性。缺失或失败单元保留 NA 与原因，不填充估计值。

## 服务器执行要求

十域 physical binding 与 canonical corpus 已在本地审计。仍需构建十域 EO 输入所需的独立 source role、source-train-only fold scaler、R1 static cache、物理校准、ordinal support 映射和目标角色。PCSA 的 `cache/fold_corpora` 只提供 canonical ID、标签、mask 和 LODO split 交叉审计，不能直接替代 EO R1 static cache。新增训练只能在服务器 GPU 执行，本地 RTX 4060 仅用于实现检查和 preflight。
