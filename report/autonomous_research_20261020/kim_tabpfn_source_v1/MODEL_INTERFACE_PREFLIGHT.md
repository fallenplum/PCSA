# TabPFN-v2 固定模型接口预检

日期：2026-10-21。阶段：**METADATA_AND_STATIC_INTERFACE_ONLY**。本报告不修改原 Kim 99-fit 实验、gate 或结果。未安装 TabPFN、未请求权重内容、未使用真实电池 context、未调用模型 `fit`/`predict`/`forward`，新增优化器更新为 0；未执行 Git。

**结论：可以准备有界人工 context 后缀验收，但当前共享环境不具备直接执行资格。** 固定包声明与现有 `scikit-learn 1.7.2`、`huggingface-hub 1.20.1` 有明确冲突。使用独立环境使声明满足、核验唯一权重身份后，仍须实测导入、FP32/CUDA 路径与完整预测接口的 query 隔离；本报告不把这些待验事项写成通过。判断置信度：元数据与已读静态路径为高；运行兼容性及内存可行性未认证。

## 1. 固定身份和唯一默认权重

源码固定为 `PriorLabs/TabPFN` 的 `9b8f498fef327548c51c17edb747f705fc7dcaac`（已登记 tag `v2.0.9_`，包版本 `2.0.9`）。`ModelSource.get_regressor_v2()` 指定默认文件为 `tabpfn-v2-regressor.ckpt`，不是从多个 checkpoint 中择优。官方 HF revision 固定为 `4972a65a1b30806315c6f92499959ffbfc69a673`。来源：[固定 loading.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/loading.py)、[固定模型树元数据](https://huggingface.co/api/models/Prior-Labs/TabPFN-v2-reg/tree/4972a65a1b30806315c6f92499959ffbfc69a673?recursive=true&expand=false)。

| 项目 | 固定值 |
| --- | --- |
| 仓库/默认文件 | `Prior-Labs/TabPFN-v2-reg` / `tabpfn-v2-regressor.ckpt` |
| 文件长度 | **44,390,977 bytes** |
| 官方 LFS SHA256 | `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` |
| Git blob OID（不是权重 SHA256） | `157133919a50d0a8a1df73f3b45768a7c0b0af58` |
| 该 revision 的仓库状态 | `gated=false`、`private=false`、`disabled=false` |
| 别名 | `tabpfn-v2-regressor-v2_default.ckpt` 与默认文件的长度、blob、LFS SHA 相同；不构成第二候选 |

上述大小、SHA 与访问状态来自官方 API 声明，**不是已下载文件的独立校验**。后续只允许固定 revision/默认文件，下载后须本地精确校验长度与 SHA，不能转用其他 checkpoint、main 或其他版本作为失败救援。API 在 web 工具中一次无法解析，已通过公共只读 HTTP 获取原 JSON 并保存来源与内容哈希；未请求任何 `.ckpt` 内容。[固定模型 API](https://huggingface.co/api/models/Prior-Labs/TabPFN-v2-reg/revision/4972a65a1b30806315c6f92499959ffbfc69a673?blobs=true)

许可须分别保留：固定源码是 **Prior Labs License 1.0（January 2025）**，该 HF revision 的权重附 **Prior Labs License 1.1（May 2025）**。两者均不能简写为纯 Apache-2.0；1.1 包含额外署名、向外提供相关产品及输出衍生模型的命名等条款，内部基准的豁免不自动涵盖公开发布。公开报告与代码应按对应许可证保留归属，不上传模型权重。[源码许可](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/LICENSE)、[该权重 revision 的许可](https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/4972a65a1b30806315c6f92499959ffbfc69a673/LICENSE.txt)

## 2. 全部声明依赖与当前环境

固定 `pyproject.toml` 有 **7 项 runtime dependency**，不直接声明 numpy。`requires-python=">=3.9"`；`build-system.requires=["setuptools", "wheel"]` 没有版本上下界，`build-backend="setuptools.build_meta"`。不把可选 dev 依赖列入运行安装要求。[固定 pyproject](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/pyproject.toml)

| 依赖声明 | 本次仅用安装元数据读到的版本 | 声明层判断 |
| --- | --- | --- |
| `torch>=2.1,<3` | `2.4.1+cu121` | 满足 |
| `scikit-learn>=1.2.0,<1.7` | `1.7.2` | **不满足** |
| `typing_extensions>=4.4.0` | `4.15.0` | 满足 |
| `scipy>=1.11.1,<2` | `1.11.4` | 满足 |
| `pandas>=1.4.0,<3` | `2.1.4` | 满足 |
| `einops>=0.2.0,<0.9` | `0.7.0` | 满足 |
| `huggingface-hub>=0.0.1,<1` | `1.20.1` | **不满足** |

另读到 Python `3.11.14`、numpy `1.26.4`、setuptools `80.10.2`、wheel `0.46.3`；TabPFN 未安装。未导入 TabPFN、torch 或 sklearn 运行模型。根代理拟建 workspace 私有 `venv --system-site-packages` 并安装满足声明的 sklearn `1.6.1` 与 hub `<1`，该方案解决的是可见版本边界；本次没有执行安装，也不将计划版本当成已落地环境。安装不得以 `--no-deps` 绕过冲突，且须核私有环境实际生效版本及完整依赖解析；不改共享 Anaconda。固定包的 OS classifier 列表未列 Windows，本身不等于禁止 Windows，也不构成其运行成功证据。

## 3. 已核 fit → preprocess → predict 的边界

本轮恰好新增读取 4 个核心文件，均固定到同一源码 commit：

| 文件 | 关键核验位置（官方文件行号） | 内容 SHA256 |
| --- | --- | --- |
| `model/loading.py` | 默认源 49–89；下载 114–276；本地加载 373–478、629 起 | `bfdccc072046d242c7d0b5c6b91f0d00c33ade9a3296adbe56f0dfbb800d6929` |
| `inference.py` | 三种 engine 的 prepare/iter_outputs，79–510 | `62470bbfdd4879dd52db86ea7a6e53ae41fbcc22379bfb2866ad906adc71a0bd` |
| `preprocessing.py` | 默认回归变换 192–202；集成与 pipeline 372–512；fit 535–670 | `fba9df553f3f7d190972a531c5627f09b88e8b8f537d298df7083f7dd972843d` |
| `model/preprocessing.py` | SafePower、pipeline、fingerprint、重排、分布变换、类别和多项式步骤 | `7da6b7c6d060a396b4aa7024fd5ac2c9bfddbc7d62029b113962cecbdaca6787` |

官方入口：[inference.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/inference.py)、[preprocessing.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/preprocessing.py)、[model/preprocessing.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/preprocessing.py)。另复核了上轮已读的 `regressor.py`、`transformer.py`、`layer.py`，未增加第 5 个新核心文件。

静态已支持的判断：

- `Regressor.fit(X,y)` 只接训练 X/y；ordinal encoder、类别推断、y 均值/标准差、各 ensemble 的行子集及 fitted preprocessors 来自训练 context。默认两类外部变换是 quantile+原特征/SVD，以及 safepower+onehot；每个成员的 RNG/特征重排在训练准备时确定。
- `fit_preprocessors` engine 准备阶段只见训练 X/y；预测调用已拟合 `preprocessor.transform(X_test)`，不对 test 重新 fit。常量列选择、quantile/Power/标准化/填补/SVD、类别编码与多项式对使用训练拟合状态。SafePower 的方差与异常列选择在其 `fit`，不是每次 test transform 重新统计；test fingerprint 是逐行的固定加盐映射。
- 训练和测试特征会拼接后进入模型，但测试 y 不作为真实值提供，训练/测试边界由 `single_eval_pos=len(y_train)` 指明。上轮已读的 item attention 限制了测试 query 的训练侧 key/value。

**仍未认证：完整端到端 test→test 无传导。** 本轮没有新增读取神经输入 encoder、部分上层 dtype/文本转换 helper 与 base dispatcher，不能由外部 pipeline 和 row-attention 两段静态证据推导整条链的数学不变性。尤其“较晚 query 行含有的计划信息不能改变较早 query 预测”是部署信息合同，必须在固定 context 下用实际公开 `predict` 验收，不能只证明单行 feature 遮挡正确。外部预处理未见 test 重新拟合，也不等于已经找到或已经排除了所有传导路径。

## 4. 精度、缓存与禁下载边界

固定公开构造默认 `n_estimators=8`、`fit_mode="fit_preprocessors"`、`inference_precision="auto"`、`model_path="auto"`、`device="auto"`、`random_state=0`。8 成员是同一权重的不同预处理/context 提示集成，不是 8 个训练 seed，不能与旧 MLP 两 seed 混计。[固定 Regressor API](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/regressor.py)

公开 API 支持指定本地 `Path`、`device="cuda"`、`inference_precision=torch.float32`。文档声明显式 dtype 不使用混合精度；已读 inference engine 确有模型和输入强制 dtype、GPU `.to(device)`、`torch.inference_mode()` 的路径。但尚未实际验证 dispatcher 返回的 autocast、模型参数/输入/输出 dtype、RTX4060 8 GiB 的峰值显存及时间，不猜速度或 OOM 结论。`fit_with_cache` 的 prepare 会执行训练 context forward 并保存 KV，资源语义不同，不能为省时悄悄切换；默认 `fit_preprocessors` 则缓存预处理，仍不是梯度训练。

**仅设本地 model_path 或 HF 离线变量不构成完整禁自动下载。** 本地文件不存在时，加载器仍可能触发下载；下载逻辑有 HF 和直接 urllib URL 两条路径，且默认取 main，未自动固定本报告 revision。底层 `load_model_criterion_config(download=False)` 会在缺文件时以 `ValueError` 停止，但 Regressor 构造并无对应公开开关，本次也未审/改其 base helper。后续调用前须先严格核本地存在、精确长度和 SHA，并在人工 context 阶段对任何网络访问失败关闭；不得调用缺失路径试探后自动补权重。固定加载代码使用 `torch.load(..., weights_only=None)`，因此只接收已核官方来源的同一文件，不用未知 checkpoint 替代。

## 5. 人工验收可以回答什么

后续有界人工阶段可在已解决依赖、已核唯一权重与网络关闭后，用**一个固定的人工训练 context** 检查：同一较早 query 单独预测、与其他 query 同批、行重排、同伴 query 改动较晚计划后，较早预测是否在预登记数值容差内一致；同时检查原始单行输入本身不含 query 之后计划。容差、forward 次数与内存失败停止须在看真实误差前另行登记，本报告不启动它们。应记录 FP32/autocast 实际状态及本地权重哈希；任何失败停止，不用改 ensemble、换权重或改版本来换取通过。

优势：这是有实际回归接口和明确固定权重的外部预训练强直接基线，可检验普通 MLP 的结果是否受有限样本估计器限制。风险：外部预训练和 8 成员集成改变了学习资源预算，性能变化不能归为单一优化技巧或新的电池机制；人工不变性通过也不证明领域泛化。48 cells × 20 queries 的完整 context 是 960 行，不是 960 独立电池；分组隔离仍须先于 context 构造。当前完整平衡队列使组/电池均权对应常量行权重，不能把这条特例推广到缺失或不平衡队列。

可以写：固定默认权重和可见依赖/接口已核，人工资格阶段有明确可执行边界。不能写：已安装可运行、已通过后缀一致性、8 GiB 必然可运行、已提升 Kim 指标、TabPFN backbone 本身构成创新。新的基线结果不回改旧 99-fit gate；若后续有效，也只能作为另立阶段的强基线证据。

本次证据缓存：`.cache/autonomous_research_20261020/literature/tabpfn_interface_preflight_20261021/DOWNLOAD_MANIFEST.json`，包含 4 核心文件、pyproject、固定 HF API 与许可证的 URL/长度/SHA。缓存只有公开源码和元数据，不含权重、电池输入或标签。
