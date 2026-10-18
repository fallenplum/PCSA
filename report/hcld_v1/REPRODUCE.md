# 复现 HCLD C01：P0 与冻结 P1

在该分支工作树中执行，使用本机既有 Python；无需安装所有 SSM/xLSTM/ODE 依赖。数据和权重不进入 Git。

公开仓库中 `*.PUBLIC.*` 是匿名投影，不能代替执行器所需的本地冻结原件。原合同、源文件检查及选中权重凭据保留原字节于执行工作树；原SHA与公开投影SHA见 `PUBLICATION_PROJECTIONS.json`。恢复执行必须具备原始数据与这些原件，并通过原执行锁校验；不能用公开投影冒充原合同。此处理未重写旧Git历史，不能声称抹除了此前已公开的本地路径或一个source产品标识。

```powershell
New-Item -ItemType Directory -Force -Path .cache/hcld_v1 | Out-Null
$hcldTestFiles = (Get-ChildItem -Path tests/test_hcld*.py).FullName
& 'D:/Anaconda/envs/tslib/python.exe' -m pytest @hcldTestFiles -q --basetemp=.cache/hcld_v1/pytest-local --junitxml=report/hcld_v1/ENGINEERING_TESTS.xml
& 'D:/Anaconda/envs/tslib/python.exe' scripts/profile_hcld.py --device cuda --microbatch 32 --output BATCH32_PROFILE.json
& 'D:/Anaconda/envs/tslib/python.exe' scripts/count_hcld_macs.py
& 'D:/Anaconda/envs/tslib/python.exe' scripts/verify_hcld.py p0
```

`profile_hcld.py` 合成有效批次共更新7次；结束不保留模型状态，不是 source-only debug fit。独立真实八源 debug 另计7 fit/560更新，数据/调试scaler身份见 P0_DEBUG_IDENTITY。C 数据实际规则、source角色重叠和认证边界详见 P0_REPORT/C_DATA_RULES，不用旧 canonical 数值替代 C。

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/prepare_hcld.py status
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_hcld.py status
& 'D:/Anaconda/envs/tslib/python.exe' scripts/run_hcld.py check-readiness
```

已有 C 数据已封存，勿在正式执行期间重建/覆盖。同一冻结锁的实际执行入口如下；若已有进程先检查 PIPELINE_STATE、私密进程锁、PID和日志，不能重复启动。driver对存活或无法确认的旧进程拒绝开第二个实例。

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' scripts/execute_hcld_c01.py --device cuda:0
```

driver严格按 source-matrix → barrier → inner → summary → final verification 执行，任一非零退出不继续；全部日志留 `.cache/hcld_v1/logs/`。source每epoch持久化模型/Adam/RNG/loader/耐心历史，可同身份精确恢复；已完成当前版本单元核验hash后跳过，不复用旧版本fit。所有source选中权重、独立重放、source-only五权重ensemble封存完成前，独立inner loader同样拒绝读取未来监督。

首次开训还须先生成 execution lock、推送并由 register_hcld.py remote-receipt 核验远端实际字节，再提交receipt并推送。本分支发布的锁与receipt才是执行身份，protocol_proposal.json不是执行锁。outer/P2/P3/第三正式seed不在driver范围。

输出辅助工具在训练登记后独立发布，不参与训练和选模。固定首task、seed2024，按source-val域内ID字典序首条画图，按全体ID字典序前32条测时延；选择规则不读取误差。CPU自检只用toy数据：

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' report/hcld_v1/delivery_tools.py self-test
& 'D:/Anaconda/envs/tslib/python.exe' -m pytest report/hcld_v1/delivery_tools_toy_tests.py -q --basetemp=.cache/hcld_v1/delivery-tools-local
```

正式driver完成56个source、56个neural inner、8个ensemble inner及最终hash校验后，才执行真实source输出与部署测量：

```powershell
& 'D:/Anaconda/envs/tslib/python.exe' report/hcld_v1/delivery_tools.py all --device cuda:0
```

辅助工具将无索引的 `cuda` 也规范为 `cuda:0`，以兼容本机 PyTorch 2.4.1 的设备内存查询。旧版输出尝试的工具和曲线receipt原字节保存在 `.cache/hcld_v1/output_attempt_1/`，原失败日志为 `.cache/hcld_v1/logs/delivery.log`；该入口修复不改变正式56个source与64个inner结果。

输出含固定source代表曲线、选中权重的真实batch1/32纯推理时延/显存、实际双模型B_ENS成本和可观测失败账本。工具不读取inner标签，不改主summary或执行锁；共享GPU上的测量有工作负载限制。辅助CPU自检通过不等于这些真实输出已经完成。
