# Local/server result merge runbook

> **归档说明**：仅当未来重新启用 AutoDL 分工时使用；当前本机矩阵无需执行服务器结果合并。

## 1. 服务器完成 baseline 组

确认：

```bash
python scripts/run_li_lodo_matrix.py --group baselines --status
```

必须得到 `total=180`、`completed=180`、`pending=0`，且两个异常列表为空。随后导出：

```bash
python scripts/export_result_pack.py \
  --stage li_lodo \
  --group baselines \
  --output dist/li_lodo_baselines_results.tar.gz
```

记录压缩包 SHA256，并通过 SCP 将该小结果包传回本机。不得传回 checkpoint、特征数组、cache 或原始数据。

## 2. 本机导入

本机 paper group 必须达到 90/90，baseline 结果的 source commit 必须全部为实验 code-lock `5b83ceeed4e2a059636bbd345cf15400f300cb2a`。后处理代码可以是之后只修改评价/打包逻辑的 commit。先备份结果包，再执行：

```powershell
python scripts/import_result_pack.py `
  --archive ".\dist\li_lodo_baselines_results.tar.gz" `
  --expected-source-commit "5b83ceeed4e2a059636bbd345cf15400f300cb2a"
```

导入器逐文件验证 manifest、相对路径、文件大小、SHA256、formal eligibility 与 source commit。已有相同文件会跳过；已有同路径不同内容时以 `RESULT-PACK-CONFLICT` 停止，绝不覆盖。

## 3. 汇合门禁与最终汇总

```powershell
python scripts/run_li_lodo_matrix.py --group all --status
```

必须得到 `total=270`、`completed=270`、`pending=0`，且 `interrupted_after_test_open=[]`、`started_not_complete=[]`。然后才可执行：

```powershell
python scripts/finalize_li_lodo.py --group all
python scripts/run_crosschem_matrix.py --resume --gpus auto
python scripts/finalize_paper_tables.py
```

流程边界为：server baseline 180/180 → 用新版 exporter 导出含 `per_sample.csv` 的 baseline result pack → SCP 到本机 → import baseline result pack → all status 270/270 → `finalize_li_lodo.py --group all`。最终主 JSON/CSV 只取 K=100；K=10/25/50 进入辅助附表；K=1--100 pooled 指标不得进入主表。任何 partial pack 只能作备份，不得据此升级论文结论。
