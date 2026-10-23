# 完整曲线探针：读取资格守卫静态复核

2026-10-23。**结论：旧身份链与纯变换可以定向复用，但旧 LOCK/READY 不证明本探针已就绪。新阶段需要独立的只读资格合同。** 本文只阅读必要源码、现有工程范围文档并计算源码 SHA256；没有调用数据入口，没有读取真实数组、权重或逐电池风险记录，没有训练、梯度更新、风险复算或 Git 操作。以下是执行前建议，不是本轮真实验收的通过声明。

## 最小执行范围

采用根端明确的范围，不重跑旧全量制品审计，不扩充诊断：

|阶段|允许范围|禁止事项|
|---|---|---|
|新 plan|定向读取旧锁、既有折/角色/制品元数据、64 个 H_STRONG source receipt、原 source 屏障及发布回执；校验本次白名单文件字节 SHA|零 `np.load` 数组解码、零 `torch.load`；不调用重建旧 manifest 的入口，不哈希 target、held prediction 或全部旧制品|
|新 qualify|576 个唯一 native prefix，只解 RAW/point_valid/coverage/soh_real/soh_encoded；32 个原 fold source_scaler，32 个 derived scaler 只解 keep；96 个原角色输入包只解 S/soh_encoded/z100/ids/domains；64 个旧 selection 预测包只解 queries|不解目标、目标 mask、features400、held 预测、grid_time 或额外 metadata；不拟合统计，不读新的 inner/outer，不计算风险|
|模型只读检查|64 个已绑定 selected H_STRONG；按原 32 batch 重放 source-selection queries；每折固定前 2 个 fit 样本检查初始 Z/C/F 等于 H；一次新未训练 probe state 的磁盘保存/恢复|不重选 checkpoint、不评估 held、不把未训练状态称为正式 checkpoint，不构造/恢复/运行 optimizer|

计划中的 96 个旧角色输入包含内部 source-held **前缀**；这不同于读取 held 标签。本阶段即使加载其前缀，模型重放仍只限 source-selection 和固定 source-fit 小样本。576 是唯一前缀数，不是 96 个角色包中重复出现次数之和。

新 native pack 可私有保存一次 576 个未标准化前缀；后续各折按原统计变换，避免将标准化 RAW 按折重复保存。该 pack 含真实曲线与管理身份，不能上传远端。不得以打包为由增加第六个 native 字段。

## 可复用的确切函数及限制

|函数|可复用部分|必须保留的限制|
|---|---|---|
|`prepare_reference_context_inputs.digest`、`fold_summary`|原角色顺序、任务、held-domain 和 membership digest 定义|输入必须来自已绑定的旧 manifest；不能自行产生新折或删域|
|`reference_transfer_common.verified_inputs(check_artifacts=False)`|旧 READ_LOCK→INPUTS_READY→INPUT_VERIFICATION→私有 manifest/DONE 的元数据身份链|仍是旧 32 折摘要制品的身份验证，不能把返回成功写成新 native 模型 ready；实现中的 `qualified.verified_parent()` 要绑定原合同源码|
|`reference_transfer_common.registered_fold`|unit 与折/task/held-domain 的一一绑定规则|该函数要求旧正式 unit；新资格应映射到旧 H_STRONG unit 后定向复核，不假造一个新 unit 通过旧列表|
|`prepare_reference_context_inputs.load_prefix`|固定 ID-hash 路径、SOURCE_ROOT containment、字节 SHA、五字段白名单和精确 shape/dtype|只在新锁冻结后调用；它本身没有完整 coverage/有限 RAW 支持验证，也没有证明上游物理来源或未来不变性|
|`reference_context_features._prefix_rows`|五字段 schema、编码仿射关系、coverage 与 point mask 一致、有效 RAW 有限、算术前清除缺失 NaN、ID 去重|它是私有 helper；若直接复用，必须把该文件和所调用上游源码纳入新 code allowlist。`fit_only=False` 不等于允许未来字段进入预测器|
|`reference_context_features._source_scaler_valid`|原统计规则/fit_role、RAW 2×3 mean/std/count、SOH 统计有效性|另需核 `train_ids_sha256` 精确等于该 fold fit IDs 的旧排序摘要；合法数值不能代替训练成员身份|
|`hcld_data.apply_source_scaler`|原 RAW 与 SOH 的精确变换顺序和 dtype；先按 point mask 清零，再按旧 2×3 统计标准化，末尾再次屏蔽|只允许已 SHA 绑定的纯上游实现；不调用 `fit_source_scaler`。得到 S 后仍按原 `keep[:100]` 将 source-constant 历史列置零|
|`run_autonomous_capacity_baselines.state_sha`、`query_positions`|原状态字节身份与 128 个 FP32 query 的定义|`state_sha` 是读取后状态核对，不是读取权限；query 是 100→4999 的记录坐标，不能称物理循环间距|
|`h_aux_route_common.old_unit`、`_old_receipt(..., verify_artifacts=False)`|fold/seed→旧 H_STRONG 的对应关系；receipt 完成/epoch/旧锁与 source execution receipt 身份|不要使用默认全制品复核。只把 selected.pt 与 selection query archive 的预登记 SHA 带入新锁；旧 source barrier 证明其已在旧训练完成时登记，不代表新任务完成|
|`run_h_aux_route_audit.load_old_checkpoint`|加载前 SHA、unit、旧 lock、epoch、model_state SHA、初始 state/head SHA、选中 state SHA 的完整检查逻辑|它接受旧 route unit/binding，不能直接把新 lock 当 route lock；仅需要 selected，不读取 last。新 reader 必须实现同等身份检查并限制本轮白名单|
|`NativeCurveInformationProbe`、`numeric_slots`|冻结 H 结构、精确 Z/C/F 输入控制、零初始化残差及 shape/dtype/有限性拒绝规则|构造器仅生成初始 H，不自动认证 selected H。必须 `base.load_state_dict(..., strict=True)` 后再次核状态 SHA，再验证输出|

最小 H 路径是：按五字段验证 native row → 原 `apply_source_scaler` → 对 S 应用原 keep 的前 100 列 → 保留原 `soh_encoded` 与 `z100=soh_encoded[99]`。anchor **不**换成标准化 S 的最后一项，也不受 keep 遮蔽；仍只加一次。RAW 不用 derived mean/std 再标准化；C 控制只在相同 fold 标准化后计算有效点 bin 均值。

## 不能直接套用的旧入口

- `prepare_reference_context_inputs.plan/verify_read_lock/build_manifest` 会经 `load_role_metadata` 解码旧角色 ids/domains；`build_manifest` 还对 prefix/receipt/**target** 三类 trace 逐一校验字节。它们不满足新 plan 的零数组及不读 target 文件范围。
- `prepare_reference_context_inputs.prepare` 会调用 `fit_training_prefixes`，重新拟合 source 与 derived 统计并生成旧摘要，不能用作本轮“只复用、不 refit”的准备器。
- `reference_transfer_common.load_inputs` 解码六个 INPUT_FIELDS，其中含 features400；其泛用性超过本轮五个旧角色字段。新 reader 应只解所登记的 S/history/anchor/ids/domains，随后执行原 H keep 规则。
- `h_aux_route_common.collect_old_binding()` 固定调用 `legacy.verified_inputs(check_artifacts=True)`，会校验全部 160 个旧输入制品字节；`_old_receipt(verify_artifacts=True)` 或 `old_baseline` 默认校验旧私有制品全集，含不属于本轮的权重端点和 held prediction。不要以“只做哈希”掩盖范围扩大。
- `h_aux_route_common.verify_lock` 的自身合同是 192 次 route 训练，还绑定旧 held-cell records 的字节身份。它可以是历史证据，但不是本轮读取资格入口，也不需要为本轮再次读取该 records 文件。
- 两个 common 模块的 `load_unit_data/read_label_packs`，以及 runner 的 `validate_source_roles/evaluate_views/save_evaluation` 都接受或产生目标、mask 或风险，当前只读资格不得调用。`predict_views` 虽禁止标签，也固定旧 auxiliary 接口并构造 dense 曲线；本轮只需直接运行 `model.base` 的 128 queries。
- `reference_context_features.transform_prefixes` 没有拟合统计，但会计算完整旧 HMR 摘要且需要 derived mean/std；不适合本轮“只读 keep、原生 RAW”的最小范围。

## 64 个 selected H 的必要检查

新私有 manifest 对每个 `(fold, seed)` 精确登记旧 unit、source receipt SHA、source barrier 中对应 receipt SHA、selected.pt SHA、旧选中 epoch、model_state SHA、原 selection query archive SHA、原角色顺序及 query grid。必须为同一 fold、同一 seed、同一选模角色，不能复用“相近”的模型或新旧 stage 中名称相同的文件。

H_STRONG 在此实现是 100→335→128→128，93,355 参数；其 state 必须精确包含六个参数 tensor：`extractor.0.{weight,bias}`、`extractor.2.{weight,bias}`、`common_head.{weight,bias}`，以及 FP32 `[128]` 的 `query_positions` buffer。应对 set、shape、dtype、有限性、全部状态 SHA 逐项核对，再严格加载进新 probe 的 base；不能以 `strict=False` 忽略额外层或 query buffer。

source-selection 重放使用同一旧 S keep、anchor、样本顺序、CPU FP32、原包版本/线程合同与 32 batch 分块，直接与旧 archive 的 queries 逐元素比较，不计算标签误差。archive 只取 `pack['queries']`，不能转成 `dict(pack)` 或对全部字段做解码。整个 NPZ 的字节哈希会触及压缩标签的字节，但**没有语义解码其 target/mask**；两类读取必须分别记录，不能都写成零文件读取。

固定 source-fit 前 2 样本的 Z/C/F 检查只验证初始输出：三者 residual 都为零、fused 与所加载 H 的输出精确相等，base 保持 eval 且参数冻结，新增层状态在三臂一致。它不验证训练后增量，也不验证真实学习梯度路径；此前合成梯度测试的适用范围保持不变。

## 反序列化与预算的如实口径

旧 loader 使用 `torch.load(..., weights_only=False)`。对已先核 SHA 的可信本地 selected.pt，**会反序列化整个 checkpoint**，可能包含旧 optimizer/RNG；只应用六参数与 query buffer，不能写成“只反序列化六参数”或“旧 optimizer 信息没有被解码”。严禁对未登记外部 checkpoint 使用这个入口。

按根端计划，总 checkpoint 反序列化 65 次：64 次可信旧完整 checkpoint、1 次新未训练 probe state 的 `weights_only=True` 磁盘恢复。后者不是选中权重或新增拟合。optimizer 对象构造、`load_state_dict` 恢复、step、反向传播、source 调试更新及正式训练均为 0；它们和旧 optimizer 状态被动反序列化是不同的计数项。

一次新未训练 state 的磁盘 roundtrip 应单独记录保存/读取 SHA、严格重建的完整状态与初始输出相等；不能据此声称正式 optimizer 恢复或断点续训已验收。只读资格 ledger 在失败时保存已完成的文件打开、字段解码和 forward 消耗，不无限重试，也不调用已耗尽的旧 8-step 合成资格。

## 新锁与 READY 需要独立证明什么

新锁应绑定自己的 code/review/acceptance、旧锁与既有 source barrier、32 个折和完整角色有序摘要、576 唯一 prefix 与相应 receipt SHA、32 source_scaler+derived keep 制品 SHA、96 原角色输入包 SHA、64 selected 与 selection query archive SHA、固定样本规则、运行环境、精确读取白名单、65 次反序列化定义、零拟合/零标签/零 optimizer 条件。锁文件及发布回执存在并经核对后才执行真实读取，不能反向用读取结果补写当作事前锁。

新 READY 只能在所有预登记检查真实通过后产生，并绑定上述锁 SHA、逐字段读取账本、32 折/64 模型计数、所有 selection replay 和固定样本初始等价、未训练状态磁盘恢复结果。旧 READY、12 项纯合成测试通过、或新 reader 自身测试通过，均不能单独替代这些实际结果。

本轮风险：前缀或旧缓存身份失配、同名 selected 对错折/seed、漏掉 H keep、anchor 单位混淆、任意 dtype/顺序变化、或不经意解码整个 NPZ。上述设计减少工程混淆；**不证明 RAW 有条件增量，不证明上游全部物理时钟/积分前提，不洗去开发暴露，更不构成 CCF 级创新证据。** 守卫逻辑静态判断置信度高；真实工件匹配及重放结果尚未执行，本报告不给出通过置信度。

## 本次查阅源码身份

以下为本次只读审阅时的 SHA256；与未来新锁中的代码表独立核对。上游别名 `HCLD_WORKTREE` 指现有 C-native 数据合同代码，不公开私有绝对路径。

|源码|SHA256|
|---|---|
|`scripts/autonomous_research_20261020/reference_transfer_common.py`|`5bf05322a4005885c31e277e459471cfbb76f2ce76915d2ec2a8403645d9d137`|
|`scripts/autonomous_research_20261020/prepare_reference_context_inputs.py`|`1dfede9f518e019523dface2eadb0cbbcefae6961d10f120eda0784748fd80fd`|
|`scripts/autonomous_research_20261020/h_aux_route_common.py`|`799deb883573cd9b41ee711d3094f0b96f2251dce84d01c8934251faa7e03743`|
|`scripts/autonomous_research_20261020/run_h_aux_route_audit.py`|`265ec4d273875f41f6095eb082353171d097ad5bbd063748581a99a1c1bcabc5`|
|`scripts/autonomous_research_20261020/reference_context_features.py`|`623f8cef0aaa5263e1af19d2ddb2d149fe56391e598dcad431120f7ab442bde5`|
|`scripts/run_autonomous_capacity_baselines.py`|`2cc23b9b15325c7cd6f1e796807c454c2bf878851ce21a6a2cd0c68217761de3`|
|`src/models/native_curve_information_probe/model.py`|`56596548ccef1ee65edc690a11d5729ef4ae9bb99e7ef9808cb0b9a4c7fac74e`|
|`src/models/c_raw_information_baselines/model.py`|`224b8508fe0fed23be468bf3953159afdab252556dcfd5362a70c02acf30611c`|
|`HCLD_WORKTREE/scripts/hcld_data.py`|`da7a31d2bc9e0611e588023cc1215c3f05e8122c4754820533ae6f97d4ce4817`|
