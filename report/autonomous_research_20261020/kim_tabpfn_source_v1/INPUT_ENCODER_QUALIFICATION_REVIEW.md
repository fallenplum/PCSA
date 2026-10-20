# 神经输入编码器与 base helper 的独立资格复核

2026-10-21；这是 `MODEL_INTERFACE_PREFLIGHT.md` 之后新增的、有界静态复核，**不追认上轮 4 文件范围已认证完整接口**。只读本地固定源码 `9b8f498fef327548c51c17edb747f705fc7dcaac`，没有读取研究输入/标签或权重、没有调用 fit/forward/predict、没有修改冻结文件或执行 Git。

**结论：继续支持开展人工端到端资格验收；尚不能宣布 query 隔离已通过。** 发现一条明确的条件性跨 query 统计路径：`VariableNumFeaturesEncoderStep` 对训练和测试全部行计算使用特征数。其是否影响固定默认 checkpoint，取决于实际 `features_per_group`、派生列的训练/测试取值及前置变换。源码中存在路径，不等于已经观测到部署泄漏；同样不能仅凭注意力 key/value 隔离将其排除。静态路径置信度高，真实触发与数值影响未测。

## 已核的状态和信息流

| 环节 | 固定源码行为 | 判断 |
| --- | --- | --- |
| `SeqEncStep.forward`（encoders 362–392） | 非 KV 缓存模式下，每次 forward 会运行各 step 的 `_fit`；传入的 x 包含训练和测试 | 不能因方法名 `_fit` 就假定它只见训练行 |
| NaN 编码（466–506） | 填补均值显式取 `x[:single_eval_pos]`；每个测试值的缺失指示局部计算 | 该均值路径只用训练 context |
| 空列/重复列 step（509–594） | 当前均直接返回输入，移除逻辑禁用或不可达 | 不应把不可达的旧协方差代码当作当前跨 query 路径 |
| 归一化（720–800） | 若 `normalize_on_train_only=True`，均值/标准差和 outlier 边界取训练行；transform 复用统计 | 配置成立时未见 test 统计重算；若 checkpoint 该开关为 False 则不同 |
| used-feature 缩放（626–664） | `_fit` 用全部 x 判断每列是否恒定，数量取 `clip(min=1)`；transform 依此缩放全部行 | **存在条件性跨 query 路径** |
| 特征位置嵌入（transformer 682–748） | 固定 seed，根据 feature-group 数生成位置向量，再广播到各 row；未根据测试值计算 | 固定列数时未见 query 行顺序/数量控制位置向量 |
| feature attention / LayerNorm | attention 在同一 row 的 feature 维；LayerNorm 归一化最后的 embedding 维 | 不把 feature attention 误写为测试 query 相互注意 |
| item attention（layer 341–395） | 有训练边界时，测试 query 的 key/value 来自训练行；普通与 test-multiquery 分支均如此 | 已读分支没有测试 query 作为其他 query 的 key/value |
| 测试 y（transformer 535–564） | 无论传入形态，测试部分 main y 被改为 NaN | 这不是未来标签反馈接口 |

来源：[固定 encoders.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/encoders.py)、[transformer.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/transformer.py)、[layer.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/layer.py)。

`loading.get_encoder` 的实际顺序是 NaN handling → input normalization → main 的 used-feature/padding step → linear；另一个处理 `nan_indicators` 的同名 step 明确 `normalize_by_used_features=False`，不能将它当成上述缩放风险。`loading.load_model` 用 checkpoint config 构建这些步骤。源码 config 的默认值为 `normalize_on_train_only=True`、`normalize_by_used_features=True`，`features_per_group` 的声明允许 1 或 2；本轮没有打开 checkpoint 认证实际值。[固定 loading.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/loading.py)、[config.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/model/config.py)

风险的最小逻辑例子是：一个两列 feature group 中，一列在训练/测试均变化，另一列在训练恒定、只在某个同伴测试 query 中变化。移除/加入该 query 可令 used count 从 1 变成 2，改变原有早期 query 的缩放。**单列组受 min=1 截断，0→1 不产生此倍率变化。** 上游会移除原始训练常量列，因而这一例子不自动构成默认完整 pipeline 的可达反例；量化/类别/SVD 等派生结果和最终实际配置仍需检查。不能据此改官方 step 或关闭它来换取通过，那会变成另一个模型。

## base helper 和可直接使用的参数

`base.initialize_tabpfn_model` 将 `download=True` 写死，并没有从 Regressor 接收禁下载参数；显式本地路径不存在也可能触发网络。`base.determine_precision(torch.float32, device)` 明确返回 `use_autocast=False`、`forced_dtype=torch.float32`、4-byte 类型。`create_inference_engine` 的映射也已确认：`fit_preprocessors` → `InferenceEngineCachePreprocessing`，`low_memory` → OnDemand，`fit_with_cache` → CacheKV。后者准备时执行训练 context forward，不是默认路径。[固定 base.py](https://github.com/PriorLabs/TabPFN/blob/9b8f498fef327548c51c17edb747f705fc7dcaac/src/tabpfn/base.py)

下列均是固定版本可识别的公开构造参数，而非新 API 或全局 monkeypatch；它们只是人工验收的可审接口示例，不构成已经运行的正式锁：

```python
TabPFNRegressor(
    n_estimators=8,
    model_path=verified_local_checkpoint_path,
    device="cuda",
    inference_precision=torch.float32,
    fit_mode="fit_preprocessors",
    memory_saving_mode="auto",
    random_state=2024,
    n_jobs=1,
    ignore_pretraining_limits=False,
    categorical_features_indices=None,
    softmax_temperature=0.9,
    average_before_softmax=False,
    inference_config=None,
)
```

其中 local path 的预先长度/SHA 校验、依赖满足与实际断网仍是调用前条件；构造参数本身不禁止下载。`torch.float32` 路由的静态语义已核，但具体 GPU kernel 的实际 dtype、数值容差、峰值内存仍须人工运行记录。不得因 OOM 或隔离失败自动换 fit_mode、checkpoint 或 dtype。

## 最小端到端人工测试

复用已另行准备的有界人工验收脚本，不增加真实数据或补救拟合。每种信息表示 HF/HP/HC/HO 保持同一个纯人工训练 context 与其监督不变，用同一公开 `predict` 接口比较以下四种请求中的同一早期 query：

1. 固定整批 query，作为参照。
2. 该 query 单独请求，检查同伴行存在与否。
3. 将参照整批行逆序并恢复索引，检查行顺序。
4. 保留被检 query 特征逐值不变，改变同伴较晚 query 的有限计划特征；应从修改后的合法计划重新生成特征，并先断言被检 query 原始 feature 确实未变，不能用改变早期输入的测试冒充传导测试。

人工标签只用于人工 context，不接入 heldout 电池标签。复用旧容量残差口径和 anchor 还原，误差用真实 Ah 单位；不将模型输出、行权重或极端测试值当作新的研究标签。容差和调用预算由独立人工协议冻结，GPU batch 改变可能带来浮点差异，不能要求未经论证的 bitwise 一致；也不能在看到误差后放宽容差。若失败，只报告具体表示/请求/配置及差值，不先行诊断为 used-feature 路径，更不借此修改官方模型重跑。

优点：这组测试直接检验拟部署的整套 API，可以发现仅看注意力 mask 会遗漏的统计或缓存路径。局限：有限人工输入通过只支持该配置及所测请求的资格，不是所有输入的形式证明，也不提供任何电池指标或创新证据。该基线的外部预训练与 8 成员集成资源预算仍需单独披露。

## 本次源码身份及执行范围

| 本地固定源码 | SHA256 |
| --- | --- |
| `base.py` | `b80fbf83b8f8a7eb69ae77c0a7f0b397a43e32c1c29b8392a0ff9ee525218837` |
| `model/encoders.py` | `e16e03c320c69dcd2e9823925d59fa20a0c52008d8cc77ca961c919c7221213e` |
| `model/config.py` | `23c9be98a870a0b3042677561d3bd410b7886c1cbd06a5e05e10d3bd8befc427` |
| `model/loading.py` | `bfdccc072046d242c7d0b5c6b91f0d00c33ade9a3296adbe56f0dfbb800d6929` |
| `model/transformer.py` | `53471f33e5adff20af64a4730b9caba49cf6490f4e2119397b81ef6b3c0f9751` |
| `model/layer.py` | `b7c230f917b3e346e1d9cc83eb9e06fd939dbbd3fe3b2c5f7a8e4b7505142754` |
| `model/multi_head_attention.py`（相关注意力分支） | `512220bbf253fb856003f7084976a478753644c9963d563ee678eb3be2c28f35` |

本报告只完成静态读取与推演，真实/人工模型调用均为 0，不用“已核接口”替代执行验收。
