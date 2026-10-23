# 正式 Z/C/F 计划与公共守卫：工程复核

2026-10-23。**common、planner 和两份新测试已实现；最终31项纯合成测试通过。尚未调用实际 formal plan，未读取真实数值数组或权重，未构造/恢复 optimizer、未执行 optimizer.step 或正式训练，未操作 Git。** 这里的零消耗只指本次新增编排工程；既有实际读取资格和已耗尽的独立8步合成资格保持原身份，不重跑、不改写为未执行。

本次新增四个源码/测试文件：`native_curve_probe_common.py`、`prepare_native_curve_probe_formal.py`、`test_native_curve_probe_common.py`、`test_prepare_native_curve_probe_formal.py`。此前已发布的14个读取资格源码和四份读取review未修改。

## 接口与正式身份

`units(seeds=(42,), folds=None)` 仅接受 `(42,)`、`(3407,)`、`(42,3407)`，按原32折、seed、Z/C/F顺序生成清单。默认仅96个P0；P1清单作为96个条件单元独立冻结，不能由默认调用隐含启动。unit包含匿名unit_id、fold/task/held_domain、mode、seed、phase、kind。私有run目录为本阶段`runs/<unit_id>`，公共source receipt按相同匿名unit分开保存。

`verify_lock(require_publication=True)`核新正式schema/status、完整优化合同与既定gate、全部源码/review/工程receipt/环境、已完成输入资格与selected-H组件身份、独立8步资格、两个固定矩阵、原source监督元数据和新执行锁出版证明。旧READ_LOCK、旧416/192屏障或单独文件存在不能替代新正式锁。source_paths包含新common/planner/runner/finalizer/driver及对应测试、分析模块、实际使用的旧独立公式/标签/纯变换代码、已锁读取14文件和合成资格9文件的去重并集；不会绑定不相关全局进展文档。任何所需源码或review尚未就绪，实际plan都应失败，不能靠当前局部测试越过。

`registered_folds(lock)`和`registered_fold(lock,unit)`只返回已SHA绑定私有manifest的原折角色；public锁只保存域、任务、计数及membership hash，不公开电池ID。`selected_h(lock,unit)`精确对应同折同seed的旧H_STRONG，保存原source/execution receipt、选中epoch/state、初始state/head和aux初值等身份。

## Planner的有界读取

planner没有 `np.load`、`torch.load`、模型构造、优化、评分、子进程或Git调用。它复核既有READY的元数据链，不再次执行读取资格或合成资格。计划阶段只校验一次共享native pack、32对原source/derived scaler、64个原selected H及64个fit/selection标签包的字节身份；不解码内容，不重新拟合统计。

背景H/H_STRONG/Ridge在正式拟合前固定为160条：64 H、64 H_STRONG、32无seed Ridge。各phase只使用其中相应seed及共同Ridge的96条。planner只读已绑定旧SOURCE_COMPLETION与source receipt元数据，把其原held prediction、selected checkpoint、Ridge grid selection路径和声明SHA冻结；**不会在plan重读背景预测或额外背景权重本体**，不重新选Ridge alpha。实际背景文件与逐点支持由新阶段屏障之后的finalizer核实。

原标签仅为每折fit/selection的既有准备包，路径固定在旧reference-transfer标签目录；没有held标签入口。旧label read manifest仅作为原source监督血缘SHA绑定，不据其target指针重建另一套数据协议。输入/标签/scaler不匹配即停止，不换数据或加新统计后继续沿用名字。

已只读核对必要真实旧JSON schema：SOURCE_COMPLETION确为288单元/416 fits，row含unit/source_receipt_sha256/held_prediction_sha256；实际F001的H、H_STRONG及RIDGE三类source receipt字段和所引用artifact文件名均与代码一致。DATA_READY有32折、各仅fit/selection，64个精确标签包路径均存在。SOURCE_LABEL_READ_MANIFEST为822,684 bytes，SHA `f9fa06e0ad9c66fb24d397606691b6a06d2df9f47b0d6d1a5d0414a90ef1dd15`，与原DATA_READY指针一致。这里只核元数据及路径，不读取目标数组、预测数组或逐电池风险记录，也没有调用真实plan。

## 数据与模型入口

`load_unit_data(lock,unit)`在新锁出版与phase门之后调用已发布的`load_fold_prefixes`，得到原fold-local输入；只复用旧`read_label_packs(oldlock,oldHunit,fit/selection)`，核电池及域顺序后附加原encoded target/mask。目标保持5000记录、float32，mask为bool；不增添评分的真实target>0.01条件到训练mask中。返回包括六数值输入、管理ids/domains/role及target/mask。后继runner须显式白名单四个模型输入，不能把标签容器直接交给预测器。

`load_held_inputs`只返回登记held角色的前缀，拒绝target/mask字段。`build_for_unit`在同样正式授权后构造native模型，核随机base初值、aux初值与已完成资格记录，重新校验旧selected字节SHA，再完整加载可信本地旧checkpoint；只把六参数与query buffer严格应用到base。原optimizer/RNG会随完整旧checkpoint被反序列化，但随即弃用，不构造或恢复旧optimizer、不应用其RNG。base必须仍为93,355参数、frozen/eval且无梯度，新分支为49,056参数，并记录对应组件身份。没有每次构造后额外跑source调试或重新验一次已完成读取资格。

## 新屏障、真实退出与出版链

`verify_source_barrier(lock,phase,check_artifacts=True)`仅接受本正式锁下完整96单元、对应phase/seed的 `COMPLETE_96_NATIVE_CURVE_SOURCE_UNSCORED` 新屏障；held标签/评分及inner/outer计数必须为0。逐单元检查逻辑COMPLETE、单次fit、epoch区间、source/execution receipt、root外部观测的 `COMPLETE_EXIT_0`、目标仓库 `fallenplum/PCSA` 的实际远端出版证明。默认还实际按字节复核每单元selected.pt、last.pt、held_predictions.npz。runner在产生屏障前另验证完整新source制品、历史、梯度和保存恢复；这里不把三个主要制品字节复核写成重新审计全部历史研究。

worker不能自行证明自身已退出或已出版；PROCESS_EXIT_RECEIPT和私有UNIT_PUBLICATION由外部driver/root在真实exit及精确提交/远端验证后生成。单位出版proof使用remote_commit；phase级EXECUTION_LOCK/SOURCE_COMPLETION/GATE_DECISION出版proof沿既有sha256与remote_head（或verified_commit）格式。只写本地source receipt不允许继续生成可评分屏障。

`assert_phase_authorized(lock,'P1')`要求P0新屏障及全部单位退出/出版链、唯一F候选、15项完整且全部通过的预注册metric checks、execution PASS、P0最终结果/private DONE/cell-records身份、root外部真实finalizer exit0和gate远端出版。不能用C/Z替换F、删掉失败检查、以两个seed均值掩盖3407失败或拿旧屏障授权。P1授权只复核已完成P0的元数据链及结果身份，不每次重扫P0所有大权重；finalizer首次评分仍调用默认严格的新source barrier字节核验。

## 实际测试与未完成项

最终命令：

```text
python -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_native_curve_probe_common.py tests/test_prepare_native_curve_probe_formal.py
```

结果为 **31 passed in 5.02s，exit0**。此前25项版本亦通过，最终以31项为准。所有测试使用人工元数据、人工数组和受控的假read/hash服务，不使用pytest临时目录，不实际调用plan，不解码真实数组或反序列化checkpoint，不执行optimizer.step。

覆盖新lock/schema/源码/阈值/清单/发布门、默认P0与条件seed、精确unit路径、P1全部metric/执行/出版拒绝条件、新96单元屏障及重复单元拒绝、单位真实exit/仓库/出版/重试/制品声明拒绝、原训练mask不增评分阈值、held无标签、selected文件SHA不符在torch.load之前拒绝。planner合成测试实际走collector，证明背景160条只哈希161个小JSON、不打开背景数值制品；输入collector只哈希指定共享pack/scaler/selected，source监督collector只哈希64个fit/selection包并拒绝held标签条目。

这些测试证明编排守卫的特定行为，**不证明真实拟合、实际checkpoint恢复、正式选模、实际资源上限、最终逐点风险复算或机制有效性**。后继root仍须汇总全部新模块测试/静态审核，生成工程receipt，再实际plan、冻结并出版执行锁后才允许正式source单元。本次没有阻断性schema或接口不一致发现。对所测守卫判断置信度高；普通CNN的真实增量、创新价值及CCF级证据仍未由本工程工作验证。
