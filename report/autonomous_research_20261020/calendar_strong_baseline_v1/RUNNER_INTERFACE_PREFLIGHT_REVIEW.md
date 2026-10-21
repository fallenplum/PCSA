# Calendar baseline runner：独立静态接口审查

结论：**所审快照的模型接口、信息预算、固定拟合清单和失败恢复规则未见阻断。** 本审查没有运行prepare、fit、模型预测或测试suite，没有读取真实INPUT/TARGETS/曲线。模型作者对wrapper的只读复核不是另一套模型实现或真实训练验收。

|审查对象|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/run_calendar_strong_baselines.py`|`5dcb64d71f57f03adfaeec28af6e84c0a876fbc53a0a7e4c3f0c06f145197db0`|
|`report/autonomous_research_20261020/calendar_strong_baseline_v1/PROTOCOL.md`|`9d6ad8da6802b423ad15497f5e29de2bc4557256e99500be345cddeca8c694e4`|
|已定稿模型core|`3dec1ef7db19913646d9535ecb253ba1d42a7335a48dc657bad3cefbab87de5e`|

确认的关键链条：

- `prepare`只加载120 train和41 val前缀；scaler覆盖120 train前缀，不按其未来支持排除。角色/已有产品身份由data绑定；没有解码TARGETS。固定十单元为HOLD、三种local函数、人口趋势、GP、两个ET、两个MLP。
- local每臂逐161前缀独立调用、保存与重载，HOLD0参数估计、LINEAR/SQRT/POWER各161，合计483；这是自身已观察四记录上的参数估计，不是偷用val未来监督。shared实际六fit，GP读取通过回执核验的人口趋势状态，未在GP内再拟合mean；36 posterior块与内部NLL/Cholesky另记。
- `epoch_checkpoint`事件虽名称不等于`checkpoint`，但payload含`selected`，所以wrapper保存整包；包内含`selected_checkpoint`、`last_checkpoint`及各自optimizer、torch及shuffle RNG。逐step前后consumption写PROGRESS，epoch末另有checkpoint；不冒称每一个step都保存完整恢复状态。
- local与shared均保存161×7306的完整网格并由持久化状态重放。MLP/其它容差分别1e-5/1e-10，h0检查为原第四比值精确相等；无裁剪、未来长度或按评分支持截断。
- source TARGETS仅shared拟合读取，val TARGETS仅MLP原先登记的选模调用读取；协议正确说明val开发曝光与最终屏障的区别。固定条件内提供容量比预测，不是未见条件/在线健康机制检验。
- `verify_lock`绑定公私锁、模型/data/metrics/scorer及各自tests/协议/方法合同哈希、前缀包/scaler和旧产品身份；prepare先核tracked commit blob。评分代码尚未完成时identity不能通过，不会提前生成有效锁。
- 独占CLAIM后遇失败保存private错误/进度并公开脱敏FAILED_NO_RETRY；完整回执仅在全工件、预测及恢复检查后产生。已完成回执可以校hash后返回，FAILED/RUNNING或已存在未完成目录不能重开fit。全十单元完成后才写预测屏障。

执行注意：wrapper显式固定`torch.set_num_threads(1)`、ET自身n_jobs1；这不能单独证明NumPy/SciPy BLAS只有一线程。若协议的“单线程”覆盖全部数值库，应由启动器在Python启动前固定OMP/MKL/OPENBLAS线程为1并记录；否则将该句限定为torch/ET。此处是执行环境声明的边界，不是新增科学资格门或模型改动建议；已向root反馈，实际启动前应对齐。

尚未验证真实优化收敛、异常时实际checkpoint可恢复、所有网格实际数值、实际耗时及未来指标复算；这些须由正式单元收据和后续独立复核给出。公开成本/回执不能替代真实模型结果。对本次静态API对接结论置信度高；没有性能/创新结论。
