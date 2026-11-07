# CPTransformer与Vanilla Mamba2-Flow来源及接口审计

## 本轮范围

本文件给出来源与任务适配建议。正式训练数0，真实数据模型前向0，target数组读取0。固定版本、输入与输出定义的证据置信度高。新模型在10LODO中的性能等待正式实验。

## CPTransformer的两个官方版本

BatteryLife官方版本由圈内MLP、记录位置编码、圈间Transformer、flatten和projection构成，projection的输出维度由output_num配置。原研究任务为电池寿命预测。BatteryMFormer作者官方仓库提供了SOH轨迹任务版本，包含current_voltage路径和SOH-only路径。本地旧CPTransformer文件与该官方轨迹版本AST完全一致。

固定BatteryLife提交为3b17bb53202e10711deae0448c91f84144bb3dd9。固定BatteryMFormer提交为febe174032ad4861fa057b9af23f5bcee8a8fb77。两者的encoder字段、最后LayerNorm及任务头存在差别，正式名称须绑定实际采用版本。[BatteryLife官方实现](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/models/CPTransformer.py) [BatteryMFormer官方任务实现](https://github.com/Ruifeng-Tan/BatteryMFormer/blob/febe174032ad4861fa057b9af23f5bcee8a8fb77/models/CPTransformer.py)

轨迹版本的num_visible_cycles等于early_cycle_threshold减seq_len再加1。100个record token的常用路径应固定seq_len为1、early_cycle_threshold为100。若按注释把seq_len置100，同时仍输入100个token，就会出现flatten宽度与head输入宽度不符。旧VIQ适配器已明确设置seq_len为1，这属于配置边界。

## 同信息任务适配

同一份标准化VIQ与point mask应在任何线性、卷积或乘法前清理无效值。两相位沿原存储顺序拼为每记录3通道、每通道300点，形成B×100×3×300。CP原生attention接收记录key mask，完全缺失时使用预登记常量dummy key保证有限输出。有效点清理和记录mask来自当前前缀。

预测前向仅接收VIQ及mask。真实SOH历史、真实SOH100、未来轨迹及未来有效长度保持监督或评分用途。官方轨迹版未使用的SOH-only embedding、SOH-only输出头及无参与计算的decomposition应从实例中删除，公开参数量应对应实际路径。

若所有模型共同沿用K40/60/80/100的BOTH监督，建议direct head配置132个已知输出坐标，依次对应40、60、80、100四个anchor位置与固定128个未来query。未来dense评分仍由128query插值生成。四个anchor均由VIQ预测。官方BatteryLife实现可通过output_num配置该维度，官方轨迹版可通过pred_len配置该维度。该变更属于预测任务输出适配，其差别须披露。

若只采用K100单前缀，129个坐标足够。旧4LODO适配保留5000行direct head，却只有128query与第100位置共129行参与主要监督，其中4871行没有主损失梯度。d_model128时这部分约62,353,671个参数。将其直接当作新的强baseline会同时保留大量无贡献注册参数及内存成本。若决定保留5000行，则应另行明确完整dense监督与公共信息预算的关系，不能静默改变监督支持。

## 事前强配置的可追溯依据

BatteryLife官方Li-ion选定配置为d_model256、d_ff64、e_layers1、d_layers12、dropout0、learning rate5e-5，所列42、2021、2024三个seed采用相同值。batch_size128为每进程数，原复现使用两个进程。该来源对应BatteryLife v4和原寿命任务，本轮是否采用仍须与统一预算一起冻结。它提供比旧d_model128、e_layers6、d_layers1、dropout0.2配置更明确的官方强设定依据。所选表未列n_heads，需从实际原命令或固定默认核定。[固定官方超参数表](https://github.com/Ruifeng-Tan/BatteryLife/blob/3b17bb53202e10711deae0448c91f84144bb3dd9/assets/Selected_hyperparameters.md)

## Vanilla Mamba2-Flow的建议身份

建议明确命名为Vanilla Mamba2-Flow（PM16，matched backbone）。直接采用原PM16，内容、z、Δ、B、C、残差均从R生成，其他局部patch、跨记录、汇聚、anchor及16维Flow与SR-111共享定义。公共参数从同一认证未训练PM16初始化恢复。

纯构造统计得到100,525个参数。局部token宽64，局部SSM使用state4、expand1、head_dim16、4个heads。跨记录两层使用state16、expand2、head_dim16、8个heads，共56,432个参数。mean与last-valid形成128维summary，condition_pool为128→64→16，state_projection为128→40→16，generator_f产生16维rate和16维mean。anchor由state与condition共同预测，decoder为16→64→1。

Flow的状态是历史summary投影出的16维预测潜变量，描述时应与局部或跨记录Mamba内部的SSM矩阵状态区分。未来query时距为已知record偏移除以1000，anchor为预测输出。

该受限实现与官方单组、full-SSM、headwise标量A、SiLU卷积和门控RMSNorm方程对应，增加显式mask恒等更新，后端为dense因果SSD。官方Mamba2当前默认state128、expand2、head_dim64，支持更多分组、部分SSM、缓存及fused/chunked运行模式。相同d_model64下默认几何的受限参考mixer为43,142参数，当前局部mixer为13,492，当前跨记录每层mixer为28,088。当前基座的维度与官方默认不同。

因此，这个控制适合检验SRSR相对相同原始选择路径的贡献。其结果覆盖固定几何和任务协议，效率评价须使用实际后端测量。论文中不应使用官方fused实现的速度数字描述此dense后端。[固定官方Mamba2实现](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba2.py) [Mamba2原论文](https://proceedings.mlr.press/v235/dao24a.html)

## 优势、风险与复用

优势是Vanilla与SR-111构成准确的同基座路由控制，CP采用可追溯官方实现并仅作输入、支持与输出任务适配。风险是CP的RUL或轨迹原任务设置与当前统一训练预算不同，网络容量和方法专属损失也不同。

旧VIQ加SOH权重的输入协议已经改变，需从头训练。现有VIQ-only四折结果只有在电池队列、每折train/validation角色、R与N、scaler、标签支持、初始化、预算、损失和选模规则全部相同时，才可作为10LODO对应单元复用。来源审计本身不认证任何旧结果复用。
