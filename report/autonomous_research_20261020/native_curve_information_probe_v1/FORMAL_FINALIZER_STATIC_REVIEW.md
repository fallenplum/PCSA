# 新 phase source 屏障后的评分工程验收

状态：**新 finalizer 的 20 个人工数据/元数据测试通过；真实 finalizer 未运行。** 本次新增正式训练、真实前缀/标签/预测/权重读取、模型实例化/forward、optimizer 更新、统计拟合及 Git 操作为 0。测试中仅对人工数组调用原指标函数、原 query 网格/插值函数及独立公式检查器；没有调用真实 common 资格链。

## 新源码与实际测试

| 新文件 | SHA256 |
| --- | --- |
| `scripts/autonomous_research_20261020/finalize_native_curve_probe_formal.py` | `927bf3bd9e95e3c460834d47f0db22080235ab4c26a0d2217436a89442e5e45e` |
| `tests/test_native_curve_probe_formal_finalizer.py` | `256184962055f50e946bcec37efc118697c0a38de406460a1ddf0bdc1bb15cb3` |

仅运行该新测试文件，未重跑旧资格、旧评分、真实 source fit 或其它新 formal 测试：

```text
python -X utf8 -m pytest tests/test_native_curve_probe_formal_finalizer.py -q -p no:cacheprovider
20 passed in 4.04s
exit_code=0
```

测试不使用默认 tmp_path：事务 claim 的排他创建由内存 fake path 验证。20 个实例覆盖新 phase 专属屏障、旧 416/192 屏障拒绝、虚假完整计数/缺单元/失败/错误 seed/未发布/提前标签/非法 SHA/缺实际计数拒绝、真实执行 guard 的 mock 拒绝先于标签入口、P0 未过时 P1 拒绝、source attempt 计数独立求和、角色和 target/mask schema、同 cohort 和 native query/dense/anchor/history 精确关系、人工九指标独立复算、篡改指标或逐点支持拒绝、Ridge 不重复为独立 seed、坏 seed 不以均值救援，以及 claim 不可重复。

## 评分与执行边界

入口显式为 `finalize(phase)`，import 不执行。先经当前已发布新执行锁、phase 资格、`common.verify_source_barrier(..., check_artifacts=True)` 默认完整路径验证全部 96 个新单元的实际退出、source/execution/publication 回执及 selected/last/held 预测 byte SHA；再核新 phase 屏障自身 publication SHA/remote head、完整矩阵与零 held/inner/outer 计数。另只重读已绑定的 96 份 source receipt JSON，独立求和 attempt 字段并与屏障 accounting、epoch、optimizer step 总数一致。**旧 416/192 开放状态单独不能解锁本入口。**

全部前置条件通过后，以 `FINALIZATION_CLAIM.json` 的 `open('x')` 创建一次性事务；已有结果、gate、DONE、执行证明、标签目录、partial 评分制品或 claim 均不覆盖。失败保留 claim、FAILED ledger 和私有失败记录，不自动重放标签读取或恢复评分。真实退出 0 的 `FINALIZATION_EXECUTION_RECEIPT.json` 必须由外层观察进程填写，finalizer 不替自己伪造退出证明。

所有背景 H/H_STRONG/Ridge 来自新锁预先登记的原 source receipt、selected、held prediction 和原 Ridge selection。路径必须精确落在原单元固定位置；不重拟合、不重新选择 alpha，不挑 checkpoint。当前 seed 的 H/H_STRONG 与无 seed 的 Ridge 共 96 份保存预测，先核 SHA 再解码。各新臂的 base query/dense 还必须逐值等于对应原 selected H_STRONG 保存预测，不以随机构造的冻结 H 冒充复用。

只有这些新权限条件成立后，内部标签读函数才调用原 `reference_transfer_common.load_held_labels_after_barrier`，保留其 original-source-train 角色、固定源目标路径和哈希规则。该旧 API 不挂入新 common/runner 的训练接口。每 fold 的所有组共享完全相同的目标与原 mask，评分支持统一为原 mask 且真实目标 `encoded*0.2+0.8 > 0.01`，剔除前 100 条；不以候选表现删电池或支持。保存目标、原 mask、逐电池风险、逐点身份摘要与标签文件 SHA 都留在私有目录。

新 target-free 预测包只允许已约定 10 字段；严格核 128 native query、5,000 点原插值、原前缀 history、encoded record99 anchor，以及 `fused query = base query + residual query` 的 float32 精确身份。额外 target/mask 字段、顺序/单位/网格冲突或非有限预测即失败。anchor 未在评分中再次相加。

## 指标、后继及交付

调用原 `score_predictions` 后，逐项调用原 `math.fsum` 独立公式检查器，在同一人工或经授权实际数组上复核九指标和逐窗口支持。容差固定继承 `rel_tol=abs_tol=1e-12`，未看结果改阈值；不称严格只有绝对容差。独立公式依赖为：

- `scripts/autonomous_research_20261020/finalize_reference_transfer.py`：`8e09d26f4570912f0d265e7976be3a261e0c7ec7fbb67d6e7e4b779439099478`。
- `scripts/run_autonomous_capacity_baselines.py`：`2cc23b9b15325c7cd6f1e796807c454c2bf878851ce21a6a2cd0c68217761de3`。

仅将全部经支持/身份验收的 cell/window 风险送入已发布的纯 `native_curve_probe_analysis.summarize`，不改其门限。P0 失败停止 F，C/Z 不替换其晋级；P0 全门通过只取得 seed42 方向资格。P1 的单 seed、双 seed 合并门均保留。合并 P0/P1 时 Ridge 必须连同目标/mask/顺序身份和风险记录精确相同，只保留一次；不把无 seed 的 Ridge 复制成独立种子。

公开输出只含匿名聚合：总体、各任务、各域、各种子、所有固定窗口的九指标和支持，及宏/原始 task-fold 出现配对比例。private DONE 绑定结果、CSV、报告、私有 cell 风险、audit 和 ledger；public gate 再绑定 DONE。P1 后继需由 common 另核 DONE/结果链、真实 finalizer exit 0、已发布 gate，而不是凭文件存在或 metric PASS 开始。**Ridge near 未被纳入 F 晋级门**，即使全门通过仍不等于超过所有强直接函数基线或达到论文最终模型要求。

## 根驱动器接口的只读补充复核

仅读取新 driver、runner、common 的源码接口及 driver 测试源，未运行这些测试或任何真实进程/Git。确认：`checked_worker_receipt` 调用 `runner.checked_receipt(unit, lock_sha, require_exit=True, ...)`；父进程 claim/log 放在 `PRIVATE/driver_runs/UID`，启动前要求 worker 的 `PRIVATE/runs/UID` 不存在，worker 专属目录由 worker 创建；publication proof 仍在 worker runs 内。child 非零或 launch 异常保留独立状态且不自动再次训练；publication-only 恢复不启动 worker、不 force push。未在这两处已修接口发现剩余冲突。

优势是标签读取、新 phase 权限、数值聚合和实际退出证明分离，且背景与三臂风险在同目标/支持上重新计算；风险是合成测试不能证明真实单元保存的制品、跨域支持或最终退出链已经通过。对所读接口与人工验收的判断置信度为高；对尚未执行的真实训练/评分效果不作通过结论。根仍需完成一次新 formal 工程集成验收及发布执行锁，本报告不授权直接评分或宣称实验完成。
