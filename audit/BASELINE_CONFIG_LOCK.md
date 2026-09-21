# Baseline configuration lock

所有 baseline 配置在服务器实验前锁定于 `configs/baselines.json`，三次 seed 仅改变随机初始化，不改变架构或超参数。配置源自当前仓库已经使用的官方 BatteryMFormer baseline 封装；论文中必须注明 released training script 经过 K=100/LODO 适配，且 exact Li-ion paper hyperparameters 并非全部公开。

| Model | Status | Input dependency |
|---|---|---|
| DLinear | LOCKED | early SOH / official corpus adapter |
| CPMLP | LOCKED | first-100 cycle curves and masks |
| PatchTST | LOCKED | first-100 cycle curves and masks |
| iTransformer | LOCKED | first-100 cycle curves and masks |
| CPTransformer | LOCKED | first-100 cycle curves and masks |
| BatteryMFormer | LOCKED | V/I/Q curves, masks, SOH, CE/EE; condition vector fixed to zero to avoid target metadata |
| TimesNet | IMPLEMENTATION_MISSING_NOT_MANDATORY | no auditable stable implementation found |

