# SambaMixer统一FP64参考推理

此规则对30个固定原source-selected模型统一使用全模型FP64。前向保留官方SambaMixer的计算方程、双向合并、跨层加权、残差、LayerNorm和Sigmoid预测头。

`reference_fp64.py`为16个原Mamba／BiSamba实例绑定参考前向。原代码中的FP32强制转换与CUDA fused调用由标准PyTorch FP64算子执行。原checkpoint的FP32张量值可在升精度后逐位往返恢复，参数数量保持4,632,985。公共评分边界仅将最终native query和anchor转换一次为FP32，随后调用原encoded、dense和指标计算。

## 调用

先按原初始化及checkpoint认证流程构建一个原始`SambaMixerVIQ`实例，并严格加载对应原selected权重。实例须使用原始`nn.LayerNorm`。

```python
from reference_fp64 import install_fp64_reference, predict_native_fp64

identity = install_fp64_reference(model)
prediction = predict_native_fp64(
    model,
    raw=raw,
    point_mask=point_mask,
    query_records=query_records,
    cutoff=100,
)
```

每单元沿用原microbatch 2。Linux执行器应关闭AMP和TF32，设置确定性cuDNN及关闭benchmark。全部30个source评价封存后统一进行target评价。实际结果优劣用于最终报告，数值规则在本轮评价期间固定。

## 有限验收

```powershell
python accept_reference_fp64.py --project ../../_baseline_validity_repair_v1 --full-model
```

Linux部署时，`--project`指向原实验源码根目录，并通过`--official-module scripts.viq10lodo_baseline_repair.official_models`选择认证的官方适配器包。

本机CPU合成验收已经覆盖独立标量递推、Mamba／BiSamba的三种长度、分批一致性、因果卷积、双向合并、完整注册架构、query排列、mask及截止后的NaN隔离。FP64方程验收使用`atol=rtol=1e-10`。与原FP32算子的安全合成输入比较使用预定`atol=2e-4、rtol=2e-3`。真实source与原FP32结果的差异单独量化。

首个本机harness尝试误用了包导出接口，随后改为读取原`models`子模块，成功完成验收。该尝试和后续验收的模型更新均为0。本机验收环境为PyTorch 2.4.1，Linux GPU与真实source验收仍需单独登记。

## 优势与风险

该实现直接执行相同递推方程，便于核对每一步计算，并将同一数值规则应用到整臂30个单元。

FP64运算仍有有限数值范围，串行参考扫描增加推理成本。FP64结果也可能与原FP32预测存在可观测差异。任意source或target单元出现登记范围内的非有限张量，该唯一规则即判失败，按任务要求保留缺失并将SambaMixer整臂移出主baseline表。

## 源码依据

官方提交`c4859fb8e2d079b31efe9a60e73d009ebafa071`中的`bi_samba.py`、`mamba_simple.py`及`selective_scan_interface.py`提供数学步骤。逐文件SHA随规则JSON封存。正式执行应另行绑定30个selected checkpoint、原source seal、数据及scaler身份。
