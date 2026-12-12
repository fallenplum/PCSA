# Stage 0：9 大外部基线源码盘点与适配器检查报告

> **盘点日期**：2026-12-11  
> **官方基线来源**：`https://github.com/Ruifeng-Tan/BatteryMFormer`（commit `febe174032ad4861fa057b9af23f5bcee8a8fb77`），与本地 `baselines/BatteryMFormer/models/` 逐文件核验。  
> **硬件与数据红线**：NVIDIA RTX A6000（48 GB，GPU 5 空闲 `48,525 MiB`）；V10 `Train_578 -> VAL_183`；`test_accessed = False`（`Test_171` 全程封存）。

## 1. 9 大外部基线盘点总表

| 批次 | 模型名称 | 阵营分类 | 实现状态 | 源码路径 | SHA256（前 16 位） | 输入模式 | 官方参数量 | 本轮新增训练 |
|---|---|---|---|---|---|---|---:|---:|
| 复用 | `BatteryMFormer (Full)` | 电池轨迹专用大模型 | **READY (REUSE)** | `third_party/batterymformer_official/models/BatteryMFormer.py` | `eb9dd6458f3fb563` | `current_voltage` + `Qwen3_total.pkl` | 24,422,675 (推理 5,126,025) | **0 次**（复用认证制品） |
| Batch A | `CPTransformer` | 电池跨圈 Transformer | **READY (EXACT)** | `baselines/BatteryMFormer/models/CPTransformer.py` | `bea3543252bd0618` | `current_voltage` `[B,100,3,300]` | 128,655,376 | 2 次 (`s42, s2024`) |
| Batch A | `CPMLP` | 电池跨圈 MLP | **READY (EXACT)** | `baselines/BatteryMFormer/models/CPMLP.py` | `ce02afe332b61b63` | `current_voltage` `[B,100,3,300]` | 2,796,168 | 2 次 (`s42, s2024`) |
| Batch A | `IC2ML` | 增量容量多尺度 CNN+Attn | **READY (EXACT)** | `baselines/BatteryMFormer/models/IC2ML.py` | `c8030cd5cedd840e` | `capacity_increment` `[B,100,150]` | 8,572,138 | 2 次 (`s42, s2024`) |
| Batch A | `TimeMixer++` (`TimeMixerPP`) | 通用多尺度时序预测 | **READY (EXACT)** | `baselines/BatteryMFormer/models/TimeMixerPP.py` | `8cdadd9991ed6385` | `current_voltage` `[B,100,3,300]` | 113,882,511 | 2 次 (`s42, s2024`) |
| Batch A | `iTransformer` | 通用倒置 Transformer | **READY (EXACT)** | `baselines/BatteryMFormer/models/iTransformer.py` | `9a6f6e5cb3cec0b6` | `current_voltage` `[B,100,3,300]` | 6,825,224 | 2 次 (`s42, s2024`) |
| Batch A | `PatchTST` | 通用分块 Transformer | **READY (EXACT)** | `baselines/BatteryMFormer/models/PatchTST.py` | `8219a1943b2e24d2` | `current_voltage` `[B,100,3,300]` | 65,478,536 | 2 次 (`s42, s2024`) |
| Batch B | `PG-LSTM` | 物理曲线约束 LSTM | **STAGE 2 BUILD** | `scripts/phase_baselines_9/batch_b_models.py` | 新建 | 跨圈曲线汇总 + `17d` 静态/锚点 | ~200K–300K | 2 次 (`s42, s2024`) |
| Batch B | `CP-Mamba` | 常规跨圈 Mamba2 | **STAGE 2 BUILD** | `scripts/phase_baselines_9/batch_b_models.py` | 新建 | 沿用 `CPTransformer` 跨圈输入/输出头 | 与 `CPTransformer` 同架构 | 2 次 (`s42, s2024`) |

- **缺失检查**：Batch A 全部 6 个开源基线源码均 100% 完整存在于官方仓库与本地 `baselines/BatteryMFormer/models/`（除 CRLF 换行外字节完全一致），**无任何 `MISSING_OFFICIAL_CODE`**，且全部 6 个模型已在本地 CPU 干跑通过实例化与前向输出形状 `[B, 5000]` 检验。

## 2. 复用基线 `BatteryMFormer-Full-V10` 认证制品核验

- `s42` checkpoint：`BMF_Full_V10_s42_ckpt.pt`（SHA256 `05922ecd101bc4e85288062bc4672e0cdef9b8f5f25728df29233be9b59bd18a`）
- `s42` 预测制品：`BMF_Full_V10_s42_val_6f6ecfdbcb83.npz`（SHA256 `3658e91c13378537ed4d09739048cc55c86fcb6820e3fddba61cc1608df589b4`）
- `s2024` checkpoint：`BMF_Full_V10_s2024_ckpt.pt`（SHA256 `d7379c821cef3e8026043997586434f7256cad6760f586f993281a3138fde8ce`）
- `s2024` 预测制品：`BMF_Full_V10_s2024_val_6f6ecfdbcb83.npz`（SHA256 `eead020b3336bbe6cc668a43c942a0c4a410d4695e653d9468c51e3c87fd53ed`）
- 历史认证成绩确认：`Cell Change MSE = 0.0008362`，`Point MAPE = 2.1644%`，`Macro MSE = 0.0007819`（双种子均值）。

## 3. 官方推荐超参对照（来自 `train_eval_scripts/train_*.sh`）

| 模型 | `lr` | `weight_decay` | `batch_size` (单卡等效) | `epochs` / `patience` | `lradj` | 关键结构超参 |
|---|---:|---:|---:|---|---|---|
| `CPTransformer` | `5e-5` | `0.01` | `512` | `250 / 50` | `constant` | `d_model=128, n_heads=4, e_layers=6, d_layers=1, d_ff=256, dropout=0.2` |
| `CPMLP` | `5e-5` | `0.01` | `512` | `250 / 50` | `constant` | `d_model=128, e_layers=4, d_layers=2, d_ff=256, dropout=0.2` |
| `IC2ML` | `5e-5` | `0.01` | `512` | `250 / 50` | `constant` | `d_ff=256, context=100, horizon=5000, L_chg=150` |
| `TimeMixer++` | `1e-4` | `0.01` | `128`（官方 2×64） | `100 / 30` | `warmup_cosine (5)` | `d_model=128, e_layers=3, d_ff=256, dropout=0.1, down_layers=2, top_k=3` |
| `iTransformer` | `1e-4` | `0.01` | `512` | `250 / 50` | `cosine` | `d_model=128, n_heads=4, e_layers=8, d_ff=256, dropout=0.1` |
| `PatchTST` | `5e-5` | `0.01` | `256` | `250 / 50` | `constant` | `d_model=128, n_heads=4, e_layers=6, d_ff=256, dropout=0.2, patch=300, stride=300` |
