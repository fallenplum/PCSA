@echo off
cd /d D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper
set PYTHONUNBUFFERED=1
set WANDB_MODE=disabled
D:\Anaconda\envs\tslib\python.exe scripts\run_selected_baselines_local.py --resume --stage all --gpus 0 >> logs\selected_baselines_scheduled.out.log 2>> logs\selected_baselines_scheduled.err.log
