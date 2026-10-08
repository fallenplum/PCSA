# M0 可审计交付与复现

## 范围

这是 Anchored Mamba2 的 source-validation development 实验；outer target 与 Na/Zn 未执行。
模型、候选和停止阈值均在 P1 前冻结。P1 是四变体×四配置×seed2024；
仅锁定 R2 与 R0 补 seeds42/3407，共32个正式fit、12个P2配对单元。
确切结果与最终决策见 `report/M0_ANCHORED_MAMBA2_MAIN_REPORT.md`，不要将开发结果当外部测试。

## 实际环境

WSL Ubuntu，Python3.12.3，torch2.8.0+cu126，mamba-ssm2.3.2.post1，
causal-conv1d1.7.0，triton3.4.0，transformers4.53.3，numpy2.1.3，RTX4060 Laptop8GiB。
实际版本与官方源码SHA以 `audit/M0_PROTOCOL_AUDIT.json` 为准。
沿用历史虚拟环境，没有升级 torch/mamba；测试pytest8.4.2局部装在M0 cache。
缺失C compiler的失败日志原样保留；补gcc（22个新包、0个升级），开发头文件只解包到用户cache。
`scripts/prepare_m0_wsl_headers.py` 生成本地编译wrapper；使用前须有gcc及可用apt索引。
该脚本不升级运行时libc/Python。其他系统可直接使用匹配的系统compiler/headers。
包版本和运行时不能保证跨机器逐位相同，所有重训应另存结果并注明环境。

## 外部只读数据

需要原始 `paper_canonical_data_v1/corpus.npz` 与原 `splits/li_lodo/{HUST,ISU_ILCC,RWTH,MATR}.json`。
corpus SHA256 为 `431eedc5b6a93f1d43a3fe7671a2873a3469faa12cfcefa5cd34d282939c997d`；
split与统计hash见 `audit/M0_DATA_LINEAGE.json`。数据不包含在ZIP或Git提交中。
设置 `M0_DATA_ROOT` 指向该数据目录，或使用runner支持的本地相邻canonical目录。
NPZ完整列需临时解压；程序立即只复制source索引，test数值不进入统计、Dataset、指标、绘图。
不加载EOL列；不写fold cache。CE/EE标准化后关闭，SOH100 anchor读取原encoded坐标索引99。

## 真实执行入口

以下命令在仓库根目录、匹配CUDA环境执行。当前机器解释器为
`/home/polaris/.venvs/tirex2/bin/python`，工作目录为本M0 worktree。

```bash
python scripts/run_m0_anchored_mamba2.py --preflight
python scripts/run_m0_anchored_mamba2.py --smoke --variants R0
python scripts/run_m0_anchored_mamba2.py --stage p1 --resume
python scripts/run_m0_anchored_mamba2.py --stage p2 --resume
python scripts/audit_m0_anchored_mamba2.py --aggregate-only
python scripts/profile_m0_matched_inputs.py
python scripts/inspect_m0_hidden_representations.py
python scripts/describe_m0_evidence.py
python scripts/plot_m0_anchored_mamba2.py
python scripts/verify_m0_delivery.py
```

P0实际运行23个pytest测试，包括CUDA forward/backward、padding、AMP及泄漏sentinel。
`--preflight` 会重新生成P0审计，不应在只读证据检查时执行。
P2入口会先校验P1门槛；不会进入outer test。训练/推理资源测试须串行使用GPU。
正式目录内已有COMPLETE时，`--resume` 验证后跳过；PARTIAL必须使用resume恢复保存的RNG与optimizer。
冒烟只运行1epoch source小批次，状态SMOKE_ONLY，不写COMPLETE。

## 权重、轻量包与验证边界

selected_model.pt 与 resume.pt 保留在本机每个正式cell目录，Git与ZIP不包含权重。
ZIP额外包含一个原T1 HUST/2024 manifest，供P0的历史初始化身份探针读取；
该历史引用的指标不作为M0主结果。原N1模型源码亦作为必要依赖纳入。
COMPLETE与manifest记录selected权重SHA；本机完整审计验证了实际权重。
ZIP中的CSV/JSON/log/图和源码足以复算已保存指标、核验协议与文件身份；
从ZIP重新执行推理需要对应权重，重新训练需要外部canonical数据与官方CUDA依赖。
新环境运行pytest需要pytest8.4.2；原机器局部test cache不打包。
`check_m0_final_safety.py` 的Git变更/历史材料检查面向完整仓库checkout，
轻量ZIP的独立证据核验使用下面的 `--evidence-only`。
不要把轻量证据检查称为模型推理复现。

```bash
# 不依赖torch，逐文件核验已有轻量证据、源码锁和MAPE聚合；明确不验证未打包权重
python scripts/verify_m0_delivery.py --evidence-only

# 当前本机完整证据+selected权重SHA验证
python scripts/verify_m0_delivery.py

# 在保留本机权重的工作树中打包；重开ZIP逐文件验证SHA
python scripts/verify_m0_delivery.py --package
```

当前formal checkpoint来自执行源码commit `ca8de0290770587d5aa0880126558da5d74a8c61`。
后续commit只增加诊断、交付和图，不修改受P0与fit source_sha256保护的训练源码。
main和历史codex分支未覆盖。最终Git远端同步与ZIP SHA见交付目录的独立verification JSON。

## 解释限制

P1选择和早停均使用source-validation；P2种子确认不消除开发集选择偏差。
四配置的同物理电池重复出现，无独立电池显著性检验或新域置信区间。
窗口/逆序/打乱只是已训练K100模型的inference perturbation，anchor仍是原SOH100。
hidden/residual范数是模型向量诊断，不代表SEI/LLI/LAM/knee。
R3容量差≤5%仍混合状态配置与容量，不是纯参数因果控制。
