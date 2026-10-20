# 信息资格串行发布控制器：独立静态复核

日期：2026-10-21。审查`scripts/orchestrate_farasis_capacity_information.py`，SHA256为`a0ad8d26fd0a6c6419d6971e62046e031f2c6792ffe35f7643da1cbd90d9e1be`。**静态PASS，无剩余阻断。** 本次不运行控制器、Git、真实prepare、拟合或评分，不读取真实观测/标签；这不是远端发布集成成功或正式拟合完成证据。

- 启动核私有锁SHA与公开预算/12单元顺序，拒绝已有HALT；全部12单元目录在任何拟合前必须空/不存在。原组矩阵不能被当作中途重跑入口。
- BOUND_PATHS覆盖core/runner/controller、对应测试、当前information协议、core与runner验收、qualifier代码/实际测试文件/协议/验收。每条路径必须解析为审阅提交中的tracked blob，当前Git canonical blob必须相同；runtime实际字节另外由runner的数据锁与验收核验。
- 公共INFORMATION_LOCK必须已经属于当前HEAD且canonical内容与当前文件相同，再向显式PCSA URL核ls-remote等于HEAD，避免只发布代码但尚未发布执行锁就开始拟合。不修改origin或全局Git配置。
- 固定12个arm×fold，每个runner单元完成16次拟合后先在私有账本登记已训练、待发布，再只stage该份公开收据。Git暂存集合不是唯一预期文件即停止；commit/push后核远端SHA，成功后才允许下单元。总计12×16=192；额外一次run-next只冻结barrier，不是第193次fit。
- 任意拟合或Git失败立即停链，无自动retry。失败账本从每份TRAINING_LEDGER重算attempted与completed，不能将推送失败的已训练单元说成尚未训练；stdout/stderr完整日志保存在私有controller目录。
- 全12网格完成后发布PREDICTION_BARRIER并核远端，然后用该真实核过的commit及barrier/公开锁SHA生成PUBLICATION_ATTESTATION，再单独推送并核远端。结尾状态明确未评分，不自动调用score或新模型。

优势是将“训练完成”与“已发布”分别记账，代码/锁发布及逐单元发布有明确停点。风险与范围：此处只审控制流程，真实32支持/产品证书、192fit、Git权限及评分仍须各阶段实际收据证明；控制器不能提升source开发研究的独立性或科学证据等级。
