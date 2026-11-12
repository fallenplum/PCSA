# Final-aware发布候选

`publish_final_candidate.py`与现有`publish.py`同目录。候选保留默认progress映射与既有身份路径，显式传入`--final`才启用最终结果映射及门禁。运行中的`publish.py`保持原文件。

## 默认progress验收

在本任务工作目录执行。

```text
python -B publication/test_publish_final_candidate.py --default-parity --snapshot private/server_public --visual-public visualization/existing_validated --output publication/review/default_parity_NAME
```

验收先复制明确元数据快照中的JSON/Python文件到独立目录，再在相同时间戳下运行原builder和候选默认builder。除`tools/publish.py`自身的新源码及其隐私扫描SHA条目，两份payload的路径与字节逐项比较。它不调用apply或Git，也不打开科学数组。

## 最终发布审阅

全部最终评分和helper完成后执行，输出目录必须为新目录。

```text
python -B publication/publish_final_candidate.py --final --snapshot private/server_public --visual-public visualization/final_validated --execution-public execution_audit/final/public --budget-public visualization/source_adaptation_budget_comparison --final-report reports/FINAL_RESEARCH_REPORT_ZH.md --dry-run --output publication/review/final_NAME
```

可以重复传`--snapshot`，按明确给出的快照顺序采用对应相对路径的最后一份文件。`--execution-public`、`--budget-public`及`--final-report`只允许在显式final模式下覆盖。

最终门禁逐项验证以下事实。

- 报告已移除可填充模板标记及`[待…]`槽。
- 最终候选已封存，数组复算为390单元；统一Samba存在明确数值失败并整臂排除时，可为360单元。
- 十域、三种子、固定模型全集及强五的十域等权全轨迹MAPE排序一致，plot/private atlas QA通过，17类51份公开图及源文件SHA与QA一致。
- 新120个source fit、source replay及target回执与merged90+30封存逐unit匹配，原selected模型身份贯通。每单元训练预算及验证次数完整，成本逻辑更新总量与120份fit相等。
- 执行审计保持`READ_ONLY_JSON_EXECUTION_ACCOUNTING_SNAPSHOT`原状态名，其完成数量、更新覆盖、source配对、5步弃用调试、四次TimeV1中止归档和E归档覆盖满足最终完整性。
- 旧新预算对照为真实两套结果，禁止用自比验收充当最终比较；四份新聚合输入SHA与最终结果匹配。
- 元数据分层精确连接576电池，当前强五、summary身份和n≥2发布规则匹配，独立QA通过。

当前pending数据、旧360历史候选、85fit成本smoke、Samba29个完成或用户授权本身都会被相应门禁拒绝。门禁通过后，来源文件在builder结束前再次做SHA稳定性检查。

## 最终映射

| 原始位置 | 发布位置 |
|---|---|
| execution_audit三个Python文件 | code/execution_audit |
| 执行审计README与合成/smoke验收 | report/execution_audit |
| 显式最终公开cost目录的EXECUTION_COST_SUMMARY.json | results/execution_audit |
| 最终visual公开聚合 | results/final_visualization |
| 最终metadata_strata十个聚合文件 | results/final_visualization/metadata_strata |
| 最终17类图 | figures/final |
| 最终旧新预算七个聚合文件 | results/source_adaptation_budget_comparison |
| 最终研究正文 | report/FINAL_RESEARCH_REPORT_ZH.md |

各目录采用固定白名单。私有执行明细、逐unit私有CSV、归档路径清单、checkpoint、原始数据及逐电池预测均保持私有。原历史发布路径由既有manifest所属文件保留机制维护。

原科学QA中的SHA描述发布前原件。`PUBLISH_MANIFEST`和`FINAL_PUBLICATION_EVIDENCE`分别保留原件与脱敏发布文件的SHA，发布字节与原件字节的身份范围明确记录。

## 合成门禁与apply

```text
python -B publication/test_publish_final_candidate.py
python -B publication/publish_final_candidate.py --apply publication/review/final_NAME --repo REPOSITORY_ROOT
```

合成测试构造元数据证明，覆盖390与明确失败整臂排除后的360，以及模板、历史候选、缺回执、错误状态、source封存、成本不全和自比冒充等拒绝情形。合成figure占位仅用于门禁元数据检查，完整builder仍执行原隐私与文件格式扫描。apply继续使用原有manifest所有权及事务恢复逻辑。

候选需经root停止自动progress发布、review差异、dry-run与审阅后再替换和apply。当前候选准备过程未执行apply、Git、训练或新target数组读取。
