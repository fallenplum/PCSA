# SR-111 统一推理效率协议

本轮复用冻结模型与 source-validation 输入进行零新增训练测量。输入来自 HUST 外层任务的 source-validation，按固定电池标识哈希选取最多 32 块电池。比较使用相同的前 100 条 provided-record VIQ、point mask、冻结 source scaler 与 128 个已知未来 query。输入中保留两个相位、每相位 150 个点和三个 VIQ 通道。输入尺寸为 batch × 100 × 2 × 150 × 3。

## 模型与权重身份

测量列表包含 SR-111、Vanilla-Mamba2-Flow、NORM、FUSE、BatteryMFormer-VIQ、IC2ML-VIQ、CPTransformer-VIQ、PatchTST-VIQ、iTransformer-VIQ、CPMLP-VIQ 和 TimeMixerPP-VIQ。每个模型单独启动进程，在同一台 RTX 4060 Laptop GPU 上串行测量。模型顺序由随机种子 20261110 固定打乱。

SR-111、Vanilla-Mamba2-Flow、NORM、FUSE、BatteryMFormer-VIQ 和 IC2ML-VIQ 的导出身份包含既有 source-selected checkpoint SHA。运行时构建原架构，严格加载导出的 state_dict，并核对注册参数数量。

CPTransformer-VIQ、PatchTST-VIQ、iTransformer-VIQ、CPMLP-VIQ 和 TimeMixerPP-VIQ 的 selected checkpoint 在导出位置缺失。它们的导出身份为 `ARCHITECTURE_ONLY_CHECKPOINT_UNAVAILABLE`，导出文件包含对应构造器的结构权重。这五项的参数量与成本用于架构描述。与最终精度配对时，应保留权重身份限制，尤其是 TimeMixer++ 的输入依赖 FFT 路由可能随已训练权重改变执行形状。

所有推理结果保存便携 state_dict、输入、scaler 哈希与导出身份。架构级成本与 selected 模型成本在结果表中分别标识。

## 精度与执行设置

| 项目 | 固定设置 |
|---|---|
| 网络执行 | PyTorch eager，eval，torch.inference_mode |
| 网络参数和浮点输入 | FP32 |
| TF32 | 关闭 |
| cuDNN benchmark | 关闭 |
| cuDNN deterministic | 开启 |
| CPU intra-op 线程 | 2 |
| OMP、MKL、OpenBLAS 线程环境 | 2 |
| 主 batch | 1、8、32 |
| 每个 batch 的测量轮数 | 3 |
| 每轮预热 | 10 次 |
| 每轮计时 | 30 次 |
| 每个 batch 保留的计时样本 | 90 个 |
| 新增优化器更新 | 0 |

“FP32”描述网络前向精度。参考尺度的分位数和中位数沿用原 FP64 NumPy 实现，CPU dense 插值也使用 FP64。整个部署链路包含这两类精度。

CPU inter-op 线程数量使用当前 PyTorch 运行时设置。线程池调度、桌面负载和 GPU 电源状态尚未完全隔离。环境回执记录 Python、操作系统、PyTorch、CUDA、cuDNN 与设备名称。

## 两个计时边界

### 预处理输入已驻留设备的网络前向

每个 batch 的 VIQ、mask 与所需参考视图先传到设备，再进入预热和计时。计时范围覆盖完整模型的输入检查、局部编码、历史编码、状态参数映射与 128 query 输出。SR-111 的双视图 embedding 和共享投影均包含在前向成本中。局部核诊断捕获关闭。

设备传输、NumPy 参考构造、CPU 输出拷贝、dense5000 插值、checkpoint 读取、磁盘 I/O 和评分在这个边界之外。

CUDA event 与 CPU 同步墙钟同时保留。每次调用前同步设备，event 包围网络前向并在结束后同步，墙钟记录同一次前向至结束同步返回。代码保存所有样本、median、p25、p75、p95、最小值和最大值。

吞吐按该 batch 所处理的电池数乘以计时调用数，再除以累计同步墙钟得到，单位为 cells/s。该数值对应同步串行调用的批处理吞吐。各次调用使用固定 source 输入，不包含在线队列、并发请求或异步流水线。

### 物理 VIQ 至 CPU 完整轨迹输出

端到端测量固定 batch 1。每次调用重新使用物理单位 VIQ 进行原 scaler 标准化。SR-111、NORM 和 FUSE 还执行前 20 条记录的参考尺度计算及参考视图构造。随后执行 host-to-device 拷贝、完整网络前向、128 query 转 CPU、合法输出量纲转换以及 dense5000 插值。最终产生 CPU 上的 5000 点 native SOH 数组，并完成有限性与形状检查。

该边界同样进行 3 轮、每轮 10 次预热和 30 次计时，总计 90 个墙钟样本。常驻模型加载、物理数据文件读取、scaler 文件读取与评分不计入请求延迟。该测量对应已加载模型接收现成内存输入的一次预测。

## 参数与显存

共享参数按注册对象去重，报告全部注册参数、requires_grad 参数、参数 bytes、buffer 元素数和 buffer bytes。部署存储引用参数和 buffer 的数值存储量，训练 checkpoint 中的优化器状态另有用途。

每轮预热后，记录模型与当前设备输入的常驻 allocated bytes，并重置 peak memory stats。随后报告该轮 peak allocated bytes 和相对常驻量的增量。该指标是 PyTorch tensor allocator 的设备内存统计。CUDA context、驱动、其他进程、系统总显存占用和 CPU 内存另有计量范围。

单 batch OOM 或其他异常保留失败回执，测量脚本继续登记其他 batch 的状态。缩小 batch 的结果必须以对应 batch 身份呈现。

## 共享设备状态

每个模型测量前后读取 nvidia-smi compute-process 快照，记录 UUID、PID 与可读取的占用量。发现其他进程时标记 `SHARED_DEVICE`。当前 RTX 4060 同时承担桌面任务，已完成回执中该字段为 `SHARED_DEVICE`，设备 UUID 在当前 PyTorch 版本返回为缺失。

这批计时适合陈述同机、同实现、当前共享环境下的部署观察。独享设备性能 claim 的许可字段固定为 false。前后两个进程快照无法覆盖测量期间的全部竞争、电源和温度变化。运行时保留完整样本与重复轮次，正文应同时列出样本波动。

## 计算量解释

当前模型使用 dense_ssd，显式构造 L × L 的因果核。局部序列长为 15，跨记录序列长为 100。该实现的 SSD 部分具有二次序列长度成本，论文效率讨论应对应这份真实执行实现。

本轮成本表主要使用真实延迟、吞吐、tensor 显存与参数存储。完整 FLOPs 尚未测得。PyTorch profiler 的 with_flops 只覆盖部分矩阵乘和二维卷积，depthwise Conv1d、指数、softplus、mask、归一化和 NumPy 参考构造需要另外计数。若后续报告 profiler 结果，应明确算子覆盖范围。[PyTorch profiler 文档](https://docs.pytorch.org/docs/2.9/profiler.html)

预热、同步、重复测量和线程控制依据 PyTorch 的 benchmark 使用说明。tensor 峰值内存使用 PyTorch CUDA memory API。[Benchmark 文档](https://docs.pytorch.org/docs/2.9/benchmark_utils.html)，[max_memory_allocated 文档](https://docs.pytorch.org/docs/2.9/generated/torch.cuda.memory.max_memory_allocated.html)

## 解释与验收

参数小、低延迟、高吞吐和低显存分别以对应实测指标判断。SR-111 与 PM16 同为 100,525 参数，SR-111 的额外双视图计算仍包含真实成本。相对基线的参数存储优势需要与实际延迟、峰值显存一起呈现。

截至方法审核时，source-selected SR-111 与 FUSE、结构级 CPTransformer 的 90 样本测量已完成。iTransformer 的首次测量因官方源码认证包缺少 train_eval_scripts/PatchTST.sh 失败，失败记录已保存。后续最终状态应以每个模型完成回执与矩阵事件文件更新，不能以矩阵主进程结束推断所有模型成功。

当前矩阵恢复器遇到 status 为 COMPLETE 的回执会复用该回执。结果审计还应检查记录中的模型、输入、scaler 哈希和配置参数是否匹配本轮固定设置。90 个调用样本属于运行时重复测量，统计区间只描述这次计时噪声，覆盖范围不包含训练随机性、其他硬件及实际现场长期负载。

## 官方 Mamba 对照的覆盖

另核对既有官方 MambaSL-VIQ 和 Mamba3-Flow 的 HUST、seed 31415 完整训练回执，并保留回执 SHA、其中登记的 selected checkpoint SHA 和官方源 commit。参数信息来自该回执的 build 字段。当前成本审核未加载这两个 selected 权重。

| 模型 | 已核定注册参数量 | 本轮延迟状态 | 当前执行范围 |
|---|---:|---|---|
| MambaSL-VIQ | 2,738,184 | 尚未测得 | 作者模型类，reference selective scan，129 个 native SOH 输出 |
| Mamba3-Flow | 163,349 | 尚未测得 | 官方 Mamba3 SISO 局部与历史 mixer，继承解析 Flow |

MambaSL 锁定 yoom618/MambaSL 的 commit 3b319dce2f03df0356301d2aa524bc7857518981。Mamba3 与 reference scan 代码锁定 state-spaces/mamba 的 commit e9594ce1c732d97440f0332fdc43170a2294dbfa。当前便携包缺少这两项的源码认证缓存和配置，本机环境还缺少 mamba_ssm、causal_conv1d 与 triton。当前 MambaSL loader 在提取 reference selective scan 前会导入 Mamba3 包，因此同样受到依赖限制。

Mamba3-Flow 历史回执登记 FP32 权重、官方 BF16 内核和 FP32 state。它与当前主表的 FP32 网络计算具有不同的精度边界。两项在覆盖表中保留参数量与延迟缺失状态，延迟、吞吐和显存未作估算。公开认证信息见 OFFICIAL_MAMBA_COVERAGE.json。本轮增加的优化器更新为 0。
