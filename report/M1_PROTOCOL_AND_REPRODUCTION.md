# M1.0 — Selective State Necessity and Degradation Information Audit

本阶段基于 M0 提交 `a3cff324d1bc07863b98978151e3a6b9036fc5c5`，在独立分支 `codex/m1-selective-state-necessity-audit` 实施。main、既有 codex 研究、M0 代码和证据保留。运行结果以本阶段完成标记及审计报告为准。

## PLAN：预先冻结的问题与预算

检验对象是当前 RAW+SOH、K100、source-validation 训练协议中跨周期 SSM carry 的增益，而非一切状态空间模型的逻辑必要性。P0 为四模型×四配置×三个种子，共 48 次新训练；P1 同样 48 次。P1 在 P0 完成后继续执行，以完成信息表示归因。P2 仅在两阶段全部配对门槛通过时实施，最多追加 48 次。配置、数据边界、选择指标及门槛见 `configs/M1_SELECTIVE_STATE_AUDIT_LOCK.json`。

全部变体共享 cycle encoder、SOH100 anchor、learned position、masked mean pooling 和原预测头，采用同一初始化、训练电池、归一化及 epoch shuffle 顺序。MLP/CNN 仅用参数计数选择隐藏宽度，不使用验证标签。等参数不等函数类，结论受此限制。

|阶段|变体|唯一意图|
|---|---|---|
|P0|R2_SPLIT|官方 conv + SSD 分步路径，重新训练的参考|
|P0|TOKEN_MLP|逐 token 变换，无跨周期混合|
|P0|LOCAL_CONV|四层 k4 causal depthwise 卷积，总感受野 13|
|P0|R2_NO_SSM|保持局部卷积连续；只向官方 scan 传递逐周期独立 seq_idx，移除 SSM carry|
|P1|ADD_ZERO / ADD_FULL|同容量、同初始化的显式趋势特征加性注入|
|P1|FILM_ZERO / FILM_FULL|同容量的趋势与 pooled representation 乘性交互|

普通 R2 和 reset 控制共用官方非融合路径。`causal_conv1d` 输入显式转换为 channel-first contiguous，避免版本 1.7 的 packed projection stride 限制。无替代扫描实现。预检核验普通路径与 M0 官方融合路径的同权重 FP32 一致性、reset 与逐周期对角 SSD 公式一致性，以及远距离依赖被消除而局部依赖仍保留。reset 下 16 个 `A_log` 参数不起作用，冻结并单独报告。

P1 的三个描述符严格复用 N13：最近 20 周期斜率、最近 50 周期斜率、最近 20 相比此前 20 周期的斜率变化，均乘 1000。描述符来自相同的已观测 SOH，不是额外观测。它们只在 K100 预测起点的 pooling 后输入，不向早期状态注入当时尚不可见的 SOH。两个读出都增加 4416 参数，输出层全零初始化。FiLM 读出不能被解释为已修改状态转移。逐通道零置、域内小批次轮换仅测推理敏感性，不是逐信号重训的必要性证明。

## 门槛与停止规则

每个预定比较要求平均收益至少 0.03 个百分点、至少 9/12 正配对、2/3 正种子均值、3/4 正配置均值，最坏配置平均回退不超过 0.15 个百分点。所有比较均须通过。门槛在任何正式 M1 拟合之前制定，借用 N13 的研究资源配置幅度及配对一致性标准，不是显著性门槛。四配置复用同一批物理电池，不作为四个独立外域试验。

P2 如获授权，将比较相同的因果滚动趋势输入和每层 3→16→4、零输出初始化适配器：逐 token 加性注入与官方 pre-softplus dt 条件化，并均设 ZERO/FULL 控制。总增加 528 参数。缺失窗口设零。前序门槛未通过时，P2 状态应明确为 `NOT_RUN_UPSTREAM_GATE_FAILED`。

## 复现与证据边界

复用已验证的 Linux CUDA 环境、官方 mamba-ssm 与 causal-conv1d。Windows 本机 Python 不用于官方 Mamba2 GPU 路径。先修复并通过预检，再登记执行源提交，再做 smoke 和正式训练：

```bash
python scripts/run_m1_state_audit.py --preflight
python scripts/run_m1_state_audit.py --smoke
python scripts/run_m1_state_audit.py --stage pipeline --resume
python scripts/audit_m1_state_audit.py
```

本机环境为 `/home/polaris/.venvs/tirex2/bin/python`。已有编译器包装脚本从 M0 本地 cache 复用，指向 `/home/polaris/.cache/pcsa_m0_build/toolchain_6e40de31bf8d`；移到其他机器需先配备匹配的系统/Python headers 与 GCC。无需改动 CUDA/PyTorch/mamba 版本。预检 pytest 依赖从本地 M0 cache 复用，其他机器可使用自身 pytest。

仅 canonical Li-ion source-train/source-validation 进入 Dataset。held-out fold 的 test 与 Na/Zn 均保持 sealed。NPZ 解压暂时物化完整列后，立即只复制 source 索引；不声称磁盘容器从未物化 outer 字节。EOL 列不加载；归一化只在 source-train 拟合。数据 root 默认共享现有 canonical corpus，也可设置 `M0_DATA_ROOT`。禁止另行切分或临时优化 outer 指标。

单卡串行、num_workers=0。每 epoch 原子保存模型、优化器、scaler、CPU/CUDA/NumPy RNG、shuffle generator、最佳状态及历史；恢复必须匹配代码、lock、lineage。完成必须具备 `COMPLETE.json`、验证结果、selected checkpoint hash 与成功退出。smoke 只有 `SMOKE_ONLY`，不计正式训练。weights 留在本地，Git 和轻量交付包只收代码、日志、轻量证据及图表；轻量证据复核与 GPU 重训是不同能力。

## 优势与劣势（风险）

优势：对 local convolution 与 SSM carry 分别控制；保留官方 kernel；共享初始化、批次顺序及泄漏边界；三种子、门槛预注册；所有负结果保留。

劣势（风险）：参数容量不能消除函数类和优化难度差异；开发验证选择偏差；四配置电池重用；reset 改变状态可用性；P1 仅审计读出；尚无独立 outer 泛化或电化学状态真值。

## 拓展思考与置信度

若局部或无递推控制表现相当，应把研究重点转向既有可观测信息的表示；若递推及条件化均通过，才有依据投入 P2。完成状态和当前开发集数字经审计后置信度高；跨域泛化及物理机制归因仍低。
