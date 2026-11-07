# CPTransformer强基线适配与有限验收

## 执行范围

已完成VIQ-only网络实现及7项合成测试。正式训练数为0，优化器更新数为0，真实电池数组读取数为0。测试用时7.24秒。

新实现位于`scripts/viq10lodo/cp_transformer.py`，官方核心类位于同包的`_cp_official_core.py`。源代码许可证与来源身份随包保存。8个选用的官方类保持原始AST不变，只隔离模块导入和类的放置位置。

## 来源和结构

采用Ruifeng-Tan/BatteryLife提交`3b17bb53202e10711deae0448c91f84144bb3dd9`中的原始CPTransformer。它包含每记录MLP、跨记录Transformer和展平线性直接预测头。该原始实现直接接收曲线，不含必须输入真实SOH的支路。

强架构沿用官方Li-ion已选超参数表的d_model256、d_ff64、e_layers1、d_layers12、dropout0与学习率5e-5。注意力头数4取自同一固定版本入口和运行脚本。官方源码和表格见文末链接。

| 部分 | 可训练参数 |
| --- | ---: |
| 每记录嵌入 | 230,656 |
| 每记录MLP | 33,600 |
| 跨记录Transformer | 3,567,360 |
| 129维直接预测头 | 3,302,529 |
| 合计 | 7,134,145 |

## VIQ-only适配

输入是标准化VIQ `[B,100,2,150,3]`和point mask。各记录相位0的150点接相位1的150点，形成官方接口`[B,100,3,300]`。相位名称沿用缓存编号。

无效点在进入任何网络计算前置零。record mask取该记录任意合法点。全部记录缺失时，开放一个由零输入和固定网络偏置产生的常数key，保持attention数值有限。该处理不依赖未来信息。

输出头使用官方可配置`output_num=129`。第0行预测第100条记录的native SOH anchor，其余128行以native SOH单位对应固定`round(linspace(101,5000,128))`。原官方任务的标量输出因此被替换成共同轨迹任务所需的129维输出。全部输出行均参与任务监督，不保留旧5000维头中未参与训练的输出行。

本轮CP采用K100单前缀主轨迹训练，无K40/60/80辅助目标。部署前向不接收SOH、寿命、来源身份或未来标签。标签和监督mask由训练端独立提供。

## 训练预算身份

`official_config()`登记Adam、学习率5e-5、weight decay0、恒定学习率、上限100 epoch、patience5。训练停止预算取自固定官方公共脚本。网络架构及batch取自固定官方已选Li-ion表。该表明确说明batch128是每进程值，使用两张GPU，故有效global batch为256。论文附录B.1未区分per-process与global，此处依据更明确的官方代码库说明。

本轮配置是预先固定的官方来源配置组合。官方公共脚本采用d128/ff256/e6/d4、batch32每进程，和已选Li-ion表不同。我们使用表中强架构与其batch定义，同时使用公共脚本的100/5训练停止预算。准备阶段曾提出的250/50扩展预算已撤销，此前正式训练数为0。主任务统一封存执行锁并启动正式训练。

## 验收

- 八个官方核心类的AST与来源清单一致。
- 原强架构维度、129维输出和固定query坐标一致。
- 通道、相位拼接和缺失点清理符合输入约定。
- masked NaN与同位置置零输入的预测逐位相同，全部缺失输入输出有限。
- K100以外cutoff、改变query坐标、受支持点含NaN均被拒绝。SOH参数无法传入部署前向。
- 全部可训练参数存在有限非零梯度，129个head输出行均有梯度。
- checkpoint恢复后预测逐位一致，独立种子构造不改变调用端CPU随机数状态。
- 输出为FP32 native SOH。将直接head输出设为0.9时公开输出仍为0.9，前向不执行encoded标签的仿射转换。主损失只使用query及anchor监督，SOH历史和寿命辅助张量梯度为空。

## 优势与风险

优势是保留原作者CP核心计算，避免把旧小宽度适配称为强基线，并通过共享数据合同执行VIQ-only预测。源码与数值接口可以逐项复算。

风险是原作者CP用于寿命标量回归，129维完整轨迹head是本轮任务适配。CP参数量大于100,525参数的PM16及SR-111，原生单前缀训练目标与SR的BOTH多前缀目标也不同。若最终采用模型各自预算，结果比较包含模型与训练策略的共同作用。不能仅凭总指标差异将全部收益归于局部选择路由。

## Vanilla控制身份

本轮Vanilla Mamba2-Flow采用原PM16 R-only匹配控制，100,525个参数。它与SR-111共享patch、局部块、跨记录块、mean加last汇聚、16维Flow和预测anchor路径。局部x、z、Delta、B、C全部读取R。

该匹配控制使用现有纯Torch密集SSD运算，局部state维4、expand1、head宽16，跨记录state维16、expand2、head宽16。官方`mamba_ssm.Mamba2`默认state维128、expand2、head宽64，且使用不同内核。这两种设置有明确差别。本轮命名不能附带官方默认Mamba2架构或fused效率结论。

## 一手来源

[固定版本CP源码](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/models/CPTransformer.py)

[固定版本已选超参数](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/assets/Selected_hyperparameters.md)

[固定版本公共运行脚本](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/train_eval_scripts/CPTransformer.sh)

[固定版本原作者Mamba2实现](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba2.py)

[原论文训练超参数说明](https://arxiv.org/html/2502.18807v3)
