# Native曲线信息探针：独立静态评审

2026-10-23。**未发现本次所读源码中必须阻断纯合成工程验收的形状、mask算术、锚定或冻结梯度错误。** 这是普通卷积信息表示控制的静态检查，不是正式数据资格、checkpoint复用证明、效果结果或创新验证。本审阅者未执行模型/测试/forward/backward/optimizer、真实数据读取、网络或Git，仅新增本报告，未改旧锁及旧代码。

## 所读精确身份

|文件（仓库相对路径）|SHA256|
|---|---|
|`src/models/native_curve_information_probe/model.py`|`56596548ccef1ee65edc690a11d5729ef4ae9bb99e7ef9808cb0b9a4c7fac74e`|
|`src/models/native_curve_information_probe/__init__.py`|`03b875c856c2ff6cb20bf3d19547138e24022124cfac384c19620a91fce52e3b`|
|`tests/test_native_curve_information_probe.py`|`578df19be0d16134f0107731a385b8158de0a5e55a7681ab303841176d4fb461`|

根报告首轮为11项PASS、1项临时目录权限失败，随后仅将合成state存取改为内存BytesIO。当前文件定义12个参数化实例；本次只阅读，**没有重跑或把当前全部实例写成由本审阅者实测通过**。测试中的手工非零head赋值不是optimizer更新，BytesIO中也只有人工构造的state，不是正式权重。

## 已核功能

- 输入严格要求非空FP32 `RAW[B,100,2,3,150]`、共同boolean `point_valid[B,100,2,150]`；history为`[B,100]`、anchor为`[B]`。有效RAW非有限值拒绝，无效位置的NaN/Inf在求和/卷积之前清零。显式支持不从数值0反推，101记录等额外形状拒绝。
- Z/C/F共用一个模型定义和同seed初始化；模式在模型外的纯函数`numeric_slots`选择，不引入额外参数、统计拟合或不同随机层。构造base及新增层均有独立CPU fork RNG，新增层的seed偏移不会改变调用者随机流。Z数值槽全零，但完整原point mask依然进入CNN，**Z不是单纯H-only**，也不能称Z不读取/验证RAW。
- C先按原mask在每记录、phase、channel的15个10点bin求均值，仅在原有效位置重复该均值；全空bin保持零。它保留每记录90个均值，即100记录共9,000个均值，**不是旧R90或M/R/D跨记录摘要**。F保留native150点数值。因而F/C检验的是共同完整mask与每记录bin均值之外的数值形状，而不是“完整RAW是否相对所有旧摘要有信息”的穷尽结论。
- base是原`build_model(100,seed)`实例，参数设为不可训练并eval；外层`.train()`后base重新eval。forward内base extractor/head包在`no_grad`中，hidden也不会通过fusion回传base。base只加一次anchor，residual不再加anchor，fused为二者之和。零初始化out使初始residual严格为0，anchor变化不改变correction路径。
- 全部RAW缺失时，curve层、record层和temporal层各自的支持门使`curve_features`为零，分母clamp避免0除0；合成测试检查这一点和有限输出。**但这不保证训练后的最终预测等于H**：fusion仍能消费frozen hidden和bias并输出非零residual，Z也有同一额外H读出能力。只有初始零头或另有明确规则才等于base，当前代码没有全缺失硬回退承诺。
- 零out初始化时上游CNN/fusion梯度暂为0是预期；head具有学习路径。人工非零head测试检查各新增模块出现非零梯度且base无梯度，未假装这证明经过真实optimizer更新后必然学习有用关系。Z数值通道权重可能不活跃，三臂总参数相同不代表有效容量、尺度或估计难度相同。

## 支持卷积与池化的准确语义

原point mask另作为第四输入通道。两级卷积的`max_pool1d > 0`表示“感受野内有任意支持”，会将计算特征支持扩展到原缺失位置；temporal支持也可跨相邻缺失记录传播。所有数值仍只来自截止前已观察点及固定零填充，未伪造新的VIQ实测值。但不能将这些扩展token称为原位置被观测，或据此宣称未跨缺口混合/形成新的连续物理阶段。

`_masked_pool`对生成特征及其感受野支持求比，pool分母是扩展特征mask，不是原真实点数。前层卷积也没有按实际支持数做partial-convolution重标定。因此缺失形态可通过支持通道、bias、门与覆盖比例影响特征；即使某处卷积中心没有观测，其邻域计算特征仍可能非零。这是当前固定encoder的明示归纳偏置，不是已经证明的观测支持去偏。Z/C/F同用该图，不能因此宣称协议/缺失解释已被排除。

phase共享卷积但按固定顺序拼接；只要一phase存在支持，记录token就可用，另一phase缺失仍保留零与支持比例区别。时间卷积只在已提供的100记录内部混合；本图没有100之后的latent推进，也没有实际未来工况、容量或长度输入。

## 当前尚未绑定的正式执行前提

类构造只生成**随机初始且立即冻结**的H，不会自动取得旧选中H_STRONG。文档要求调用者加载/绑定正确checkpoint，但当前没有正式source角色、旧权重身份、scaler/keep、同电池顺序、hash或执行锁门禁，也没有真实训练器/选模规则。合成state保存恢复不能替代这些正式来源约束。

`numeric_slots`要求传入已按对应fold统计标准化的RAW，本模块不认证或拟合该统计。形状100不证明上游cutoff、C版本、150点单位或mask血缘；有效数据合同仍须由后继独立身份守卫提供。当前实现与测试没有授予实际source数据访问，没有新增正式训练结果或预算。

置信度：**高，限所读图、张量广播和测试所表达的工程性质；真实学习与条件增量未验证。** 优势是普通编码器、共同mask/参数图及冻结H让信息表示问题较清楚；风险是支持扩张、压缩C与旧摘要不同、H读出校准能力、活跃路径及未知来源偏差仍可解释差异。当前不支持新颖性、物理状态或泛化效果主张，也不改变任何既有STOP。
