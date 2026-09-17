# AutoDL runbook

> **归档说明**：这是已暂停的 6-baseline AutoDL 方案。当前运行的是本机 BatteryMFormer/CPTransformer/iTransformer 108-cell 矩阵；除非重新决策恢复服务器方案，否则不要照本文启动 180-cell 任务。

## 1. 上传

将 Git 仓库克隆到服务器代码盘。将 `dist/paper_canonical_data_v1.tar.gz` 单独上传至 `/root/autodl-tmp/`；禁止把数据包、IP、口令或 token 提交到 Git。

## 2. 环境与数据

```bash
cd /root/autodl-tmp/battery-tsfm-bdtf-paper
conda env create -f environment.yml
conda activate battery-paper
python scripts/verify_server_pack.py --archive /root/autodl-tmp/paper_canonical_data_v1.tar.gz --extract-to data
```

## 3. 强制门禁

```bash
python scripts/audit_server_hardware.py --output audit/SERVER_HARDWARE.json
python scripts/preflight_paper_matrix.py --mode server
```

若未输出 `READY-FOR-LI-LODO`，不要启动昂贵矩阵。特别检查 GPU 数量/显存、空闲磁盘、canonical 与 split 哈希、vendor 代码、模型配置锁、Git 安全状态。

## 4. 正式锂电 baseline 矩阵

已经开始的 baseline cells 必须继续使用实验 code-lock commit `5b83ceeed4e2a059636bbd345cf15400f300cb2a`，不要在 180/180 前切换 commit，避免同一结果包混用实验代码版本。评价与打包脚本的后续修订只能在全部训练完成后拉取。

```bash
python scripts/run_li_lodo_matrix.py \
  --group baselines \
  --config configs/protocol/li_lodo_k100.yaml \
  --seeds 42 2024 3407 \
  --resume \
  --gpus auto
```

服务器只运行 DLinear、CPMLP、PatchTST、iTransformer、CPTransformer、BatteryMFormer，共 180 cells。**服务器不运行 A0-PM、Full、Final，也不需要下载 Moirai pretrained checkpoint。** 环境保留 `uni2ts` Python 包不代表运行时会下载 Moirai 权重；baseline group 的代码路径不会调用 Moirai、Hugging Face 或 LoRA。

编排器按 cell 写入 `outputs/li_lodo/<dataset>/<model>/seed<seed>/`。一个 cell 只有在 `DONE.json` 同时包含 `formal_table_eligible=true`、配置、split、数据哈希及预期产物时才会被跳过。单 cell 失败不会删除其他完成结果。

查看进度：

```bash
python scripts/run_li_lodo_matrix.py --group baselines --status
```

预期 `total=180`。建议长时间训练每 20 分钟查看一次，不要高频轮询。中断后重复同一 baseline-only `--resume` 命令。

## 5. 导出 baseline 小结果包

确认 180/180 后再更新到包含 fixed-K 后处理的最新版代码；不要用更新后的 commit 继续训练新的 cell。新版 exporter 会额外保留小型 `test_predictions/per_sample.csv`，用于回传后严格筛选 K=100。

```bash
python scripts/export_result_pack.py \
  --stage li_lodo \
  --group baselines \
  --output dist/li_lodo_baselines_results.tar.gz
```

只有 180/180 个正式 cell 完成时才可生成完整包。`--allow-partial` 仅用于断点备份，不能用于最终汇总。归档必须包含每个 baseline cell 的 `test_predictions/per_sample.csv`；只含全前缀 `per_cell.csv` 的旧包不能生成 K=100 主表。把结果包传回本机后，严格按 `MERGE_RUNBOOK.md` 导入并最终汇总。
