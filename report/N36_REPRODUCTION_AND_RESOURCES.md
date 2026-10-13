# N36 复现与资源

父SHA：fe3e47e41f19afd399f8d975067fefe688de133f；拟合前commit：1fb2466653112ea193ac2e3deb8e1827d24a5faf；lock SHA：d4a7126236ee0f7d2173954ced3cb73540c6cbbd973dc24145448b72b95ae89f。

运行：`D:/Anaconda/envs/tslib/python.exe -X utf8 scripts/run_n36_batch.py --stage all --resume`。初次准备执行run_n36_p0.py、freeze_n36.py，然后Git提交并保存P0/LOCK_COMMIT.json；已有lock不覆盖，已完成模型按工件SHA复用，不重新inner评分。报告模块明确按UTF-8读取，避免Windows默认GBK；建议OMP_NUM_THREADS/MKL_NUM_THREADS=4。

实际forecaster fits=24；P1 CPU fits=768；P4 readout fits=2880；P2 skipped slots=40。GPU参与run walltime=0.083293h，非GPU busy time；P1=34.97s，P4=84.08s另计。

{
  "python": "3.11.14 | packaged by Anaconda, Inc. | (main, Oct 21 2025, 18:30:03) [MSC v.1929 64 bit (AMD64)]",
  "torch": "2.4.1+cu121",
  "platform": "Windows-10-10.0.26200-SP0",
  "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU"
}

保留真实selected state与embedding在ignored .cache/n36_*，逐hash见P4/SELECTED_STATE_AND_EMBEDDING_INDEX.csv。不上传raw NPZ、checkpoint和日志中的外部敏感信息。训练resume保存optimizer/scaler/四种RNG/best state；completed恢复只核验SHA。Profiler仅supported ops，不等于完整FLOPs。

完整恢复命令已经成功退出，保留全部24个训练manifest原哈希且新增拟合0次，见REPORTING_RECOVERY.json。原报告回调异常日志保留在TRAINING_EXECUTION_LOG.txt；报告缺失模块与GBK解码问题均在训练完成后修复，没有修改冻结模型或评估门槛。

15张PNG均经过实际视觉检查，SVG保留可编辑文字；图表当前哈希见FIGURE_VISUAL_QA.json。2,490条电池MAPE独立复算全部通过，最大误差0.000001136522pp。代码最终14项测试通过，机器审计详见DELIVERY_AUDIT.json。发布文件逐字节SHA和体积登记在ARTIFACT_INVENTORY.csv；raw data与选中weights是本地必要依赖，其路径与SHA可审计，但GitHub代码包不包含这些数据，不能称为下载即独立运行的完整数据包。
