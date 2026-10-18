# 复现本轮 HCLD 工程检查

在该分支工作树中执行，使用本机既有 Python；无需安装所有 SSM/xLSTM/ODE 依赖。数据和权重不进入 Git。

```powershell
New-Item -ItemType Directory -Force -Path .cache/hcld_v1 | Out-Null
& 'D:/Anaconda/envs/tslib/python.exe' -m pytest tests/test_hcld_contracts.py tests/test_hcld_data.py tests/test_hcld_training.py tests/test_hcld_bmf.py -q --basetemp=.cache/hcld_v1/pytest-local --junitxml=report/hcld_v1/ENGINEERING_TESTS.xml
& 'D:/Anaconda/envs/tslib/python.exe' scripts/profile_hcld.py --device cuda
& 'D:/Anaconda/envs/tslib/python.exe' scripts/finalize_hcld.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_hcld.py
```

`profile_hcld.py` 合成有效批次共更新7次；结束不保留模型状态，不是 source-only debug fit。profile 原始 JSON 记录运行时所有相关源文件 SHA。修改相关代码后须重跑 profile 以验证新身份；不要只改其 SHA 字段。

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/prepare_hcld.py status
& 'D:/Anaconda/envs/tslib/python.exe' scripts/prepare_hcld.py prepare-c
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_hcld.py status
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_hcld.py check-readiness
```

当前 `prepare-c` 和 `check-readiness` 应返回 BLOCKED 且非零退出码；这是缺失科学合同的真实状态，不是允许绕过的检查。尚未实现正式 fit CLI，不能把本文件当作完整 P1 实验复现说明。
