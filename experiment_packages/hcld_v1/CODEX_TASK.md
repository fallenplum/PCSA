# 交给Codex：HCLD新研究轮

阅读README、01–05及protocol_proposal.json。本包只有详细规格，没有smht_reference.py那样的既成模型代码，不能报告“原模型测试全部通过”。请自行按02实现模块与测试；validate_package.py只是完整性检查。

## 范围和顺序

1. 只读定位PCSA各相关工作树，确认父提交4693f62003df1e5febeaa036e16e584580de3ae0及最新研究状态。新分支建议`codex/hcld-observation-dynamics-v1`；已有同名先检查，不能覆盖。N46/SMHT与旧scope锁原样保留。
2. 以01最小数据合同实现C数据版本。修复前缀因果路径，不强求全历史缓存回放。先固定source样本调试，再对全部拟纳入记录执行规则核验，输出DATA_CONTRACT与cohort差异。新数据/大文件保留本机，不复制旧分数。
3. 按02实现SOH、RAW patch、region内容读取、局部时间Transformer、健康/时距query、辅助头、硬mask/all-missing fallback。先只完成Transformer载体，不自动安装/下载所有SSM/xLSTM/ODE库。
4. 实现TEST_MATRIX中必要工程项，运行source-only小批可学习性和profile。记录实际参数/梯度/单位/更新次数。debug训练单独计数，丢弃状态后正式随机初始化。
5. 数据/代码条件满足后，生成并推送execution lock和远端登记，再运行P1单配置56个单元。未满足硬数据合同则只交付具体阻塞和最小修复，不以“RAW探针没赢”停止网络设计。
6. 所有source-only选择封存后才统一开启本批inner。先完成全部七组，不能中途看到H_FULL某个域差就另换网络。真工程错误停止受影响组，版本化修复。
7. P1完成后提交RESEARCH_REPORT、per-battery/seed、phase/horizon支持、分支诊断、实际耗时/显存、失败记录。按03给PROMISING/INCONCLUSIVE/COMPONENT_SIGNAL/STOP_CURRENT建议。
8. P2/P3、第三seed、超参扩展、外层LODO/外部数据不是默认自动执行范围。需要按具体失败证据登记最小下一批；不要自动给所有骨干×所有loss×所有mask做笛卡尔积。

## 必须创建的实现交付

建议目录：
`src/models/hcld/{soh.py,patch.py,regions.py,temporal.py,fusion.py,model.py}`；
`scripts/{prepare_hcld,run_hcld,finalize_hcld,verify_hcld}.py`；
`tests/test_hcld_contracts.py`；
`configs/HCLD_EXECUTION_LOCK.json`；
`report/hcld_v1/`；`results/hcld_v1/`；权重`.cache/hcld_v1/`。

测试至少覆盖：后缀不变性、phase边界、shape/单位、mask/NaN、全RAW空回退SOH、多key注意力和梯度、query共享、ΔZ、梯度进入两分支、单次step、有效batch梯度累积、state resume、query整数/浮点坐标、future不入forward、source-only scaler/coverage、完整cohort评分、条件metadata不可偷加。

model inference返回张量预测；target/mask/IDs只在外部训练/评价使用。记录样本总长仅作评价支持，不用于未来query缩放。

## 不得执行

- 覆盖旧canonical、删除负结果、改现有split后称未见测试、根据inner选择LR/质量阈值/删样本。
- 给新模型额外真实温度/材料/未来工况，同时baseline只用S/VIQ。
- 将全stage结论替代单个模块归因，或把STOP_CURRENT说成整个物理/RAW方向无效。
- 拿回归输出差异冒充严格互信息，拿attention图冒充因果机理。
- 把缺失/处理后/外推标签都称实测，或从eol_index恢复不存在的失效事件。
- 为了跑通修改全局环境/代理/停止其他用户训练；需要隔离环境或资源变更先写清影响。

用户未来可以选择简化模型继续，只要保留原full失败并重登记假设；已有模块不妨碍创新，关键是解决明确问题并给出相应证据。
