# Resource Split Orchestration Report

> **历史资源拆分方案**：本文中的 server 180-cell 与 all 270-cell 计划已经缩减为本机 3 个 selected baselines、Li+Na/Zn 共 108 cells。保留本文只为说明旧决策和工具来源。

状态：工程补丁、门禁与测试均已通过；本机正式 paper group 已达到 90/90。服务器 baseline 尚未完成并回传，因此全量 270-cell 汇总仍被门禁阻止，不把 paper-only 结果表述为全模型最终结论。

## 1. 修改文件

- `scripts/run_li_lodo_matrix.py`：增加 all/baselines/paper 分组、分组 status 与 formal resume 门禁。
- `scripts/run_paper_cell.py`：续跑命中需与 formal/smoke eligibility 一致。
- `scripts/export_result_pack.py`、`scripts/import_result_pack.py`：小结果包导出、验证和无覆盖导入。
- `tests/test_resource_split.py`、`pytest.ini`：资源拆分与结果包测试及测试发现范围。
- `docs/server/AUTODL_RUNBOOK.md`、`docs/server/MERGE_RUNBOOK.md`：服务器 baseline-only 和回传汇合流程。
- `src/paper_bdtf/k_slice_metrics.py`、`scripts/finalize_li_lodo.py`、`scripts/finalize_paper_tables.py`：将论文主评价修正为固定 K=100，并单列 K=10/25/50 辅助切片。
- `scripts/export_result_pack.py`：保留 baseline 的 `per_sample.csv` 与 paper 的 fixed-K 小型派生 CSV，使服务器结果可按 K=100 汇总。
- `tests/test_k_slice_metrics.py`、`tests/test_resource_split.py`：验证 K=100 不会与早期前缀混合，以及结果包保留 context 行但排除预测数组。
- `audit/RESOURCE_SPLIT_STATUS_AUDIT.json`、`audit/RESOURCE_SPLIT_GIT_DIFF_AUDIT.json`、`report/RESOURCE_SPLIT_PREPATCH_AUDIT.md` 与本报告。

## 2. 明确未修改的 scientific files

`configs/`、`data/`、`baselines/` 及既有模型/训练实现均未修改；seed、LODO split、模型架构、训练目标与正式 epoch 未修改。新增的 `k_slice_metrics.py` 只修正离线评价切片：主指标固定 K=100，明确废止 K=1--100 pooled 主结果。

## 3. Cell counts

- all：目标 10 datasets × 9 models × 3 seeds = 270；本机当前 90/270（只含 paper group）。
- baselines：目标 10 × 6 × 3 = 180；尚未由服务器回传至本机，当前本机 0/180。
- paper：目标 10 × 3 × 3 = 90；已完成 90/90，pending=0，`interrupted_after_test_open=[]`，`started_not_complete=[]`。

## 4. formal_table_eligible 安全处理

编排器只有在 `DONE.json` 的 `formal_table_eligible` 严格为 true，且数据、split、配置、主产物哈希全部匹配时才跳过 cell。带 `--epochs` 的 smoke 仍标记为 false，测试验证其不能命中正式 `done()`。

## 5. Result pack 边界

已生成修正评价口径后的 `dist/li_lodo_paper_models_k100_results.tar.gz`（90/90 cells，780 个 payload 文件，1055340 bytes，SHA256 `dcb3ff91f58cf7fcef3040a19e33d565a8bd051f75302d293b173d35f467beea`）。新增 90 个 per-cell 固定 K 小型 CSV；主指标只报告 K=100，K=10/25/50 为辅助结果。包含 DONE/run manifest/validation-test 锁、运行摘要、逐 cell 指标和小型汇总 CSV/JSON；独立归档审计确认未包含 checkpoint、`.pt/.pth/.safetensors`、`.npy/.npz`、大数组、cache 和原始数据。manifest 记录相对路径、大小、SHA256、dataset/model/seed/stage、formal flag 与 source commit。导入时验证路径穿越、哈希、scope、commit 与冲突，绝不覆盖不同内容。

## 6. pytest

PASS：fixed-K 修正后复验为 `12 passed in 0.13s`。其中新增测试专门防止 K=100 与早期前缀再次混合。

## 7. 本地 GPU

PASS：本机 NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB）可见；90 个正式 paper cells 已在该 GPU 上完成。完成后空闲采样约 2321--2377 MiB，为 Windows WDDM/桌面进程占用，并非训练仍在运行。

## 8. Moirai load

PASS：A0-PM 与 Full 各 30 个正式 cells 均完成，且共享 LoRA/Moirai 产物存在；这是比单次 import 更强的端到端加载、训练和推理证据。

## 9. Local preflight

PASS：`python scripts/preflight_paper_matrix.py --mode local-package` 返回 `READY-FOR-LI-LODO`，7 项检查全部为 true。

## 10. Code-lock commit SHA

正式 90 个 cells 的 `run_manifest.json` 一致记录为 `5b83ceeed4e2a059636bbd345cf15400f300cb2a`（提交信息：`Record resource-split code lock`）。90 个 cells 未混用代码版本。

## 11. 本机正式 paper 命令

```powershell
python scripts/run_li_lodo_matrix.py --group paper --config configs/protocol/li_lodo_k100.yaml --seeds 42 2024 3407 --resume --gpus auto
```

禁止传 `--epochs`。

## 12. 服务器 baseline 命令

```bash
python scripts/run_li_lodo_matrix.py --group baselines --config configs/protocol/li_lodo_k100.yaml --seeds 42 2024 3407 --resume --gpus auto
```

服务器不运行 A0-PM/Full/Final，也不触发 Moirai 权重下载。

## 13. Merge/finalize

本机 paper 90/90 → 导出 `dist/li_lodo_paper_models_k100_results.tar.gz`；待服务器恢复后 baseline 180/180 → export baseline result pack（必须包含 `per_sample.csv` 的 context 字段）→ SCP 回本机 → 在相同 source commit 上 import → all status 270/270 → `finalize_li_lodo.py --group all` → cross-chem matrix → `finalize_paper_tables.py`。两份最终汇总的主指标均只允许 K=100；partial pack 与 K=1--100 pooled 指标均不具有主表资格。

## 优势与风险

优势：资源分工显式、服务器不承担 Moirai 下载与计算、formal resume 与结果回传可审计；本机 paper group 已完整结束，无需用同卡双开承担 OOM 风险。风险：服务器 baseline 仍未完成并回传，两端 source commit 必须严格一致；在 270/270 前不得运行最终统计或升级论文结论。

置信度：本机 paper 90/90 完整性为高（状态函数逐 cell 校验数据、split、配置和主产物哈希，且全部 formal eligible）；全模型结论当前不评级，必须等 baseline 回传并达到 270/270 后判断。
