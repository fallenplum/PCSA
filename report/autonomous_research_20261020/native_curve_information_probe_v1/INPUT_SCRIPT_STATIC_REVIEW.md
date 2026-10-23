# 原生曲线输入与 H 复用脚本：静态及合成守卫复核

2026-10-23。**新读取脚本与守卫测试已实现；最终 48 项纯合成测试通过。实际 plan、qualify、真实数组读取、checkpoint 反序列化、统计拟合、optimizer 操作与新增正式训练均为 0。** 这不是实际 576 个前缀或 64 个既有模型的资格通过声明。

## 实现范围

仅新增 `scripts/autonomous_research_20261020/native_curve_probe_inputs.py`、`tests/test_native_curve_probe_inputs.py` 及本报告；不修改旧源码、旧缓存或旧锁，不安装 SafeIO overlay。脚本的 SafeIO 显式绑定本阶段私有及公共输出根。

`plan` 不调用旧 `verify_read_lock/build_manifest/collect_old_binding/load_inputs/load_unit_data`，也不调用统计拟合器。它定向核对旧 route 锁和 source 屏障、旧 reference 锁和已发布 288-unit/416-fit source 屏障、旧六文件输入资格链，以及 64 个 H_STRONG 的 source/execution receipt。它仅对登记的 576 个 prefix/receipt、32 对 scaler/keep 制品、96 个旧角色输入包、64 个 selected 和 64 个 selection archive 做字节校验；不会打开 target、held prediction 或 last checkpoint。旧 label read manifest 仅作为已冻结元数据字节身份绑定，不把其中 target 指针复制进新 manifest。

原生路径必须精确对应 `HCLD_C_V1/private_cells/sha256(uid)/(prefix.npz|receipt.json)`。内部路径重定向、路径穿越、错 root、错 ID-hash 目录和错 unit 的同名文件均拒绝。新 manifest 私有保留管理 ID/角色，public 只保留匿名 fold/unit、域、数量及哈希。

`qualify` 仅接受 caller 指定的 READ_LOCK SHA，检查新 lock/manifest、源码、四份 review、工程 receipt、继承元数据的哈希及新锁发布回执后，独占建立 `QUALIFICATION_CLAIM.json`。之后只解码登记字段：

|输入制品|数量|实际允许解码的成员|
|---|---|---|
|native prefix|576|RAW、point_valid、coverage、soh_real、soh_encoded|
|一次保存的共享 native pack|1|上述五字段及 ids/domains；必须精确七成员|
|原 source_scaler JSON|32|复用已有统计；核原 fold fit 成员 SHA，不拟合|
|原 derived scaler NPZ|32|仅 keep，不解 derived_mean/std|
|原角色输入 NPZ|96|S、soh_encoded、z100、ids、domains，不解 features400|
|旧选中模型 selection archive|64|仅 queries，不解标签、mask、dense prediction|

旧 NPZ 可以合法含本轮不解码的历史字段；代码显式按成员取值，不转换整个 archive。所有 NPZ 拒绝重复成员名。源数据的全部五字段保存在一份私有共享 pack，做一次七成员持久化相等检查；不生成 32 份大 RAW 包。整包压缩标签字节被 SHA 校验不等于标签成员被语义解码，两个口径保持区分。

每折每角色调用已审阅的 `transform_native_prefixes`，复用原 source 统计与 FP32 顺序，并对模型 S 应用原 keep[:100]。原 encoded anchor 不遮蔽、不重标定；RAW 不再套 derived z-score。原角色输入顺序、域、历史、anchor 和模型 H 必须逐元素一致。内部 held 仅检查前缀一致，不运行模型或标签评分。

## 模型资格及计数

每折 seed42/3407 共 64 个 selected H：加载前重核 source/execution receipt 和 selected 文件 SHA；加载后核旧 unit/lock/选中 epoch、初始 state/head、选中 state SHA、精确六参数及 query_positions buffer。严格加载进 frozen/eval base；source-selection 按原 batch32 重放 128 queries，要求逐元素完全相等。

旧 `torch.load(weights_only=False)` 反序列化完整可信本地 checkpoint，因此旧 optimizer/RNG 也被解码；只应用 H 的六参数及 query buffer，不构造、恢复或调用 optimizer。固定每折原 fit 顺序前两行检查 Z/C/F 初始 fused 恰等于所加载 H，共 192 次 probe forward；另有 64 次相同小样本的独立 base 参照 forward。source-selection base forward 的总数由各折 selection 支持和 32 batch 规则精确导出。

仅 F001/seed42 保存一次新未训练 probe state，`weights_only=True` 读取，严格恢复全部 state 并对固定 F 输出做一次相等检查。因此本次资格预算为 65 次 checkpoint 反序列化：64 个旧完整 checkpoint 加 1 个新未训练 state；不称为正式 checkpoint 或 optimizer 恢复。逐 unit 保存 base 初值、选中 state、aux 初值 SHA，并核同 seed 的 aux 在所有折相同；base 在所有 forward 后保持相同 SHA、冻结、eval、无梯度。

READY 是最后写入的完成标记：先完成私有 artifact manifest、COMPLETE ledger、DONE 和 IO 回执，再写 public INPUTS_READY。后继 API 要求新 READY/DONE/ledger/manifest 完整链、新 READY 发布回执、64 个不同 unit 的逐项状态绑定、精确实际计数，以及共享 pack 的指定路径/SHA。任何失败标记或不完整证据使入口停止。资格中失败保存私有完整异常与公共 error class/阶段/计数，不公开私有路径或管理 ID，不自动重试。

## 对外接口

- `verify_read_lock(expected_lock_sha, require_publication=True)`：元数据守卫，返回 `(lock, private_read_manifest)`，不解码数值。
- `verify_ready(expected_lock_sha)`：验证新发布 READY 完成链，返回 `(private_read_manifest, private_artifact_manifest)`，不解码数值。
- `load_fold_prefixes(expected_lock_sha, fold_id, role, counts=None)`：仅允许已登记 fit/selection/held，返回 RAW/point_valid/coverage/S/soh_encoded/z100 六数值数组，加 ids/domains 管理数组及 role 字符串；没有目标入口。该接口每次解压共享 pack，后继 runner 应按 fold/role 加载并持有，不能逐 batch 调用。

CLI 为 `plan` 或 `qualify --lock-sha <sha>`；真正执行须先由根端完成工程 receipt 和新读取合同的冻结/发布。本报告不启动它们。

## 已实际运行的测试

最终命令：

```text
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_native_curve_probe_inputs.py
```

最终 **48 passed in 8.62s**，进程正常退出。测试不使用 pytest 临时目录、不保存或反序列化合成 checkpoint、不调用 optimizer。较早的 31 项及 47 项版本亦通过，最终证据以 48 项版本为准。

覆盖：精确 ID-hash 路径、重定向/穿越/错 root/额外 target 拒绝；四类 NPZ 惰性字段白名单；重复成员、错 SHA 在解码前拒绝；中途字段失败保留实际消耗；新锁/代码/元数据/发布门；错角色、重复 fold/unit；旧 READY 不能解锁；新 READY 的 artifact/DONE/ledger/计数、unit 状态、发布及失败门；H keep 与 encoded anchor 分离；source scaler fit 成员；精确 H state/query buffer；错 seed/折及选中 SHA 在 torch.load 前拒绝。

另用完整**人工元数据**构造 32 折、576 个假 ID、64 个假 H receipt、288-unit 假旧屏障，实际调用 collector；`np.load`、`torch.load`、广泛旧验证器和统计拟合器均替换为报错桩，collector 仍完成，并断言只哈希 576 对 prefix/receipt、96 个旧输入、64 个 selected/selection archive，target/last/held prediction 从未被哈希。这没有调用真实 plan，也没有读取真实元数据内容作为其输入。

尚未覆盖：真实旧缓存是否与所有登记 SHA 相同、实际 source-selection 的逐位数值重放、真实共享 pack 保存/磁盘恢复、64 个可信 checkpoint 的完整反序列化兼容性和实际峰值内存。它们必须在新读锁冻结发布后由资格执行证明，不能由本报告或合成测试外推。共享 RAW 本体约 207 MB 未压缩，实际还有支持、临时堆叠/变换和压缩开销，源码中的一次共享存储不等于已测得资源上限。

静态守卫与合成拒绝条件的判断置信度高；真实数据/模型复用资格尚未验证。资格即使通过，也没有预测效果、独立泛化或新机制创新证据，不恢复已停止研究方向、不触碰 outer、不洗去历史开发暴露。
