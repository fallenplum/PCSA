# OC-Mamba V3 复现指令手册

本文档提供从零复现 OC-Mamba V3 全部验证产物（Preflight G1–G5、8 个新增单元训练、Source Seal、Target Access Gate、因果机制诊断与自动化测试）的标准命令。所有命令均在仓库根目录（分支 `codex/oc-mamba-v3-mechanism-validation`）下执行。

## 1. 环境要求

- Python >= 3.10，PyTorch（启用 CUDA FP32，代码内自动强制关闭 TF32 以保证可复现性）。
- 已具备历史只读依赖资产：
  - `research/eo_ddssm_p1b/P1B1_SOURCE_SELECTIONS_SEALED.json`
  - `research/eo_ddssm_v1_repair/R1_SOURCE_CALIBRATION.json`
  - `.cache/eo_ddssm_p1b/p1b1_fits/{ISU_ILCC,MATR}__Route-10__{2024,1234}/{selected.pt,source_predictions.npz}`
  - `.cache/eo_ddssm_final_validation/p3_data/{ISU_ILCC,MATR}/{train,val,test}.npz`
  - `.cache/eo_ddssm_final_validation/p3_static_cache/{ISU_ILCC,MATR}_{train_masked,val_clean,test_clean}.npz`

## 2. 阶段执行流程

```bash
# 阶段 A: 运行 Preflight G1-G5 门禁，生成冻结审计、参数对等审计与 EXECUTION_LOCK.json
python -m scripts.oc_mamba_v3.preflight

# 阶段 B: 仅使用 source train/val 训练全部 8 个新增单元 (V3-A1, V3-A2 x ISU_ILCC, MATR x 2024, 1234)
# 可通过 --folds / --arms / --seeds 拆分到多机/多进程并行执行
python -m scripts.oc_mamba_v3.trainer

# 阶段 C: 源域独立选型封存 -> 目标域单次开闸评测 -> 独立分数重放校验
python -m scripts.oc_mamba_v3.evaluate

# 阶段 D: 生成全部 9 张诊断 CSV 表与双层裁决 RESEARCH_DECISION.json
python -m scripts.oc_mamba_v3.diagnostics

# 阶段 E: 运行交付物完整性、RFC-8259 JSON、卫生与历史零篡改自动化测试
python -m pytest tests/test_oc_mamba_v3.py -v
```

## 3. 并行拆分示例

若需拆分为单单元任务并发执行，可分别调用：

```bash
python -m scripts.oc_mamba_v3.trainer --folds ISU_ILCC --arms V3-A1 --seeds 2024
python -m scripts.oc_mamba_v3.trainer --folds ISU_ILCC --arms V3-A1 --seeds 1234
python -m scripts.oc_mamba_v3.trainer --folds MATR     --arms V3-A1 --seeds 2024
python -m scripts.oc_mamba_v3.trainer --folds MATR     --arms V3-A1 --seeds 1234
python -m scripts.oc_mamba_v3.trainer --folds ISU_ILCC --arms V3-A2 --seeds 2024
python -m scripts.oc_mamba_v3.trainer --folds ISU_ILCC --arms V3-A2 --seeds 1234
python -m scripts.oc_mamba_v3.trainer --folds MATR     --arms V3-A2 --seeds 2024
python -m scripts.oc_mamba_v3.trainer --folds MATR     --arms V3-A2 --seeds 1234
```
