# 最终执行与迁移恢复复核

**结论：本轮执行交付核验通过。** 24次新增训练、16个复用单元和40个核心评价均已完成；本地80份预测档案的身份与支持验收、完整桥接和服务器COMPLETE有限输出清单均已通过。该结论是执行与工件完整性结论，置信度高；模型收益及机制解释另见研究主报告。

## 有界迁移证据

仅检查MATR的A-only、seed3407这一登记单元。计划迁移前保留的40个文件全部匹配登记SHA，包括update1900的完整last/selected快照、历史、BEGIN及36个1901–1936梯度INTENT。该单元迁移前1–1936的1936份COMMIT逐文件SHA均匹配登记；36个INTENT的previous_attempt、next_state、COMMIT内容及梯度参数顺序连续，且原初始化和执行锁一致。此处未将单元检查扩展到全矩阵逐步日志。

最终receipt与本地核心验收均确认：该单元完成2900次正式成功更新，选择update1900；恢复账为materialized=36、original_pending=0。备份选中权重与最终选中权重SHA一致，原历史前缀和BEGIN得到保留。

## 异常与计算成本

1次计划SIGTERM导致原controller记录RuntimeError；原始失败文件保留于resolved_incidents，SHA与迁移操作及resolution一致。调度事件保留恰1次对应的非零退出（-15）；全部24份source训练receipt到齐后继续原流程。当前未解决的pipeline/训练失败为0。

**迁移额外新增逻辑更新为0，额外物理优化器重放为36次。** 这36次恢复已有梯度INTENT，不计为新增独立训练轨迹；正式训练总更新仍按40单元主账中的24个新增训练统计。未持久化训练batch与未完成验证的可能重新计算上界各为1，本报告不把该上界解释为已测得的实际次数。

完整快照、INTENT与COMMIT的保存和哈希链加强了恢复身份与连续性证据，但本检查未执行优化器重放、未重建模型或梯度前向，也没有证明跨GPU的完整数值轨迹逐位相同。

## 最终交付凭据

- 正式新增成功更新合计：85100，预算上限96000。
- COMPLETE有限输出列表：33个文件，全部SHA匹配。
- LOCAL_DELIVERY_VERIFICATION：PASS；24个新fit、16个复用、40个eval及80个预测档案。
- LOCAL_BRIDGE_COMPLETE：完成；24个fit和40个eval实体已保存本地，诊断/cutoff传输为0。
- 执行锁SHA：`ae28e8c475438c3920ab004195989b77791f13421cc8e7179ddab627d75dc5ec`。
- COMPLETE SHA：`3245be5217c61929949ae63787fe1b95468667a3af1caa3f0f397ae64451766d`。
- 本地交付验收SHA：`cde6191eeefd55a8b118bfda2aa39d041d5390ecd82f04d75092832cac97cdc5`。
- 本地桥完成凭据SHA：`6536fee616f12640f24b90d4583b115c3485196c0d47f7aaacc7c805bb59eeb1`。
- 私有迁移操作SHA：`f001b7a2445784db2ef7a3ba4c1d8c2087495797268584936b52732a5b29cb91`。
- 原controller失败SHA：`4b020720099724434f7409dfa4dfb6f9b3e4dfcb7e6a15a7f581191bec8145d2`。
- 原异常解决凭据SHA：`b400aa0fac8413d8691e6cb83af4142b4e54e8204f6f31da865d4df3ff678c86`。

## 原始执行视图与公开视图

上述COMPLETE哈希核验针对服务器原始执行视图。原P0执行日志包含私人执行路径，因此原始P0与其COMPLETE绑定文件须原样保留；完整性通过不代表该原始视图已满足公开脱敏要求。若后续生成公开脱敏视图，应另存原始文件到公开文件的映射收据，不能改写科学锁、原P0、原COMPLETE或训练评价数值。本检查未验收后续脱敏视图。

完整权重、optimizer/RNG、标签、mask和梯度INTENT保留于授权本地。本补充报告及其聚合验收JSON仅含计数、哈希和检查范围。本检查新增训练0、模型前向0、优化器构建/更新0、预测或RAW数组解码0。
