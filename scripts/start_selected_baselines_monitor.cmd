@echo off
cd /d D:\develop\patchtst\battery_ai\battery-tsfm-bdtf-paper
D:\Anaconda\envs\tslib\python.exe scripts\monitor_selected_baselines_local.py --interval-seconds 1800 >> logs\selected_baselines_monitor_scheduled.out.log 2>> logs\selected_baselines_monitor_scheduled.err.log
