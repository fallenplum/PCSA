# Server runbook

> **归档说明**：旧服务器执行手册，不代表当前实验状态。当前工作流见 `docs/05_REPRODUCTION.md`。

```bash
tmux new -s li_lodo
python scripts/run_li_lodo_matrix.py \
  --config configs/protocol/li_lodo_k100.yaml \
  --seeds 42 2024 3407 \
  --resume \
  --gpus auto
```

中断后原命令重新执行即可；只跳过 `DONE.json` 哈希仍与数据、split、配置一致的 cell。

```bash
python scripts/finalize_li_lodo.py
tmux new -s crosschem
python scripts/run_crosschem_matrix.py \
  --config configs/protocol/crosschem_k100.yaml \
  --seeds 42 2024 3407 \
  --resume \
  --gpus auto
python scripts/finalize_paper_tables.py
```

回收时只下载 `results/`、`audit/`、`report/` 和各 cell 的 `DONE.json`、manifest、日志摘要、per-cell CSV；不要回传 checkpoint、feature cache 或完整预测数组。
