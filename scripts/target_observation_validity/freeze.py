"""Preregister uniform source rules before any new model score table."""
from __future__ import annotations
from datetime import datetime, timezone
from . import common as C
from .observation import RULE_CONFIG
from .preflight import verify_ancestry

RULE_TEXT = '''# OBSERVATION_RULES_V1：容量观测支持规则

本规则在新模型比较前冻结。适用于原登记576电池的所有合法source/validation/inner角色，不按电池ID、域表现或模型误差调整。原P1 NO-GO、原模型权重、输入、scaler、anchor、128个Query和旧目标数值保持不变。本任务新增神经训练与优化更新均为0。

## 观测支持与值来源分开

- `supported`：本记录存在可定位的放电容量积累，容量峰值能归属该放电段或其连续非充电尾段；静态分母、字段单位可解释。
- `invalid`：明确没有放电或登记独立容量来源的占位/充电记录，或容量、分母有确定的非有限/符号错误。
- `uncertain`：有低倍率负电流、阶段/时间/容量峰值归属或必要字段证据不足；不强行判真值。
- `missing`仅表示对应坐标没有记录，和上述三态分开。坐标存在不等于容量有效。
- `target_value_origin`独立记录；未知历史加工版本不自动移入uncertain。原值被保留也不使其成为认证SOH。

## 统一的记录级判定

读取原命名字段V/A/Ah/s与静态nominal容量×DoD；单位依据提供产品字段和已查转换代码，不是仪器校准证明。不按全生命周期最大容量重新归一化。

沿用C工程相位阈值 I < −0.01×nominal_Ah。合法放电点要求time/V/I/Qd有限、V>0、Qd≥0。保留原样本索引，仅连接原索引相邻、时间严格递增、dt不超过合法相邻正dt中位数10倍的点。容量回退拆开积累段；至少2个点且至少1条严格正容量增量边，不另设容量幅度或SOH大小阈值。

容量最大值落在有积累的合法放电段内可支持。若最大值只在其后rest/低电流尾段，必须有连续原索引、合法有限值、严格正时间、同样gap上限、容量不回退且没有明显充电的路径。不能把全记录最大值与不相连的放电段硬拼。

局部重复/回退时间不使整个记录失效，其他完整合法段仍可提供证据。放电但容量恒定、零容量伴放电、容量峰值无法归属、只有低于工程阈值的负电流均为uncertain。完整阶段信息只显示充电/rest且无独立来源为invalid，包括正容量carry和全零I/Q占位。

不以低于0.8、低于0.01、突降、相邻记录容量相等或预测困难判无效。正常量化重复容量保留。部分放电允许按冻结静态DoD得到operational capacity proxy，不称标准RPT或已识别物理退化状态。

独立容量与低倍率例外注册表为空：当前提供记录/已核转换未给出可精确绑定provided-cycle的例外。ISU另有RPT表但被分开处理/重编号，不能无映射补真值。该限制不阻止其他来源可解释的记录完成审计。

## 范围、终点和成本

主要支持范围provided-cycle101–5000；不把provided-cycle称为已核物理循环。每块电池仅建立一次record-level摘要，各任务复用，不重采样未来VIQ为150点。实际pickle反序列化读取整个对象的未来字节，不能声称只打开几个点。

终点同时记录旧processed末端、其观测支持、全已检查有效容量的首次≤0.8及之后回升。只有检查过范围内所有有效观测都无穿越，才称该范围未观测到穿越；最后一点>0.8不足以证明。跨缺口只给观测区间，不插值精确EOL。无效占位导致的旧截止不构成有效EOL。旧末端后支持仅列可恢复候选，不补标签、不延伸评分。

## 冻结权重评分

- L：原bridge mask、原值、epsilon=1e-6 MAPE，复放并保留原NO-GO。
- L0：当前bridge预测/坐标/原值上应用`mask & decoded_y>0.01`，分母`max(decoded_y,0.01)`；MAE/RMSE同支持。只叫旧N36评分公式重放，不叫旧全流程复现。
- V：`原mask & supported`；U：`原mask & uncertain`。两者保留原processed值，不补缺口，不新增目标。
- 新诊断主指标native SOH MAE，再RMSE。每电池→每域等权→seed等权；无支持域为NA，不当0。
- V/U MAPE仅严格正目标子支持，不另调epsilon；披露非正点数、最小正值及正值≤0.1的加法贡献。MAE本身不能修复错误标签。
- `B_joint`每域固定为V近端h1..100和远端h401..4900均有支持的同一批电池；全部模型/seed用同一批，近远保持同一域权重。中端h101..400，不用真实寿命比例。
- dense插值报告左右Query域支持数及集合交/并、两端/单端/无支持；精确Query节点另列零权重端与实际活跃节点。旧实际训练支持和V潜在监督分开。
- 配对风险先各电池各seed再seed均值；seed/query不当独立电池。固定seed3407、2000次域内配对电池bootstrap，所有模型/seed/Query同步抽样；非开发选择校正，非新域泛化证明。

## 预注册和修复边界

制定规则只使用来源代码及按每域首个合法source、首两条post-prefix记录取的固定来源例子，未看新支持分数。分类代码哈希和配置见同名JSON。发现程序错误可版本化修复并披露，不因D结果修改规则。source-query改变则所有受影响N/A/D/Ridge均列未来refit；source-val改变不能假装拥有全部旧epoch预测。此次不执行任何重选、refit、P2或outer评分。
'''

def freeze_rules():
    verify_ancestry()
    C.require(not (C.REPORT / "OBSERVATION_RULES_V1.json").exists(), "RULES_ALREADY_FROZEN")
    path = C.REPORT / "OBSERVATION_RULES_V1.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(RULE_TEXT, encoding="utf-8", newline="\n")
    identity = {
        "plan_id": "PCSA_TARGET_OBSERVATION_VALIDITY_20261028",
        "version": "OBSERVATION_RULES_V1", "baseline_commit": C.BASE,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_precedes_new_model_comparison_tables": True,
        "classification_config": RULE_CONFIG,
        "classification_code_sha256": {
            "scripts/target_observation_validity/observation.py": C.sha(C.ROOT / "scripts/target_observation_validity/observation.py")},
        "rules_markdown_sha256": C.sha(path),
        "diagnostic_primary": "native_SOH_MAE",
        "bootstrap": {"resamples": 2000, "seed": 3407, "unit": "within_domain_paired_unique_battery_all_seeds"},
        "mape_small_positive_target_max": .1,
        "new_neural_fits": 0, "optimizer_updates": 0, "outer_scoring": False,
        "preserve_historical_decision": "P1_NO_GO",
    }
    C.write(C.REPORT / "OBSERVATION_RULES_V1.json", identity, exclusive=True)
    return {"status": "FROZEN", "rules_sha256": C.sha(C.REPORT / "OBSERVATION_RULES_V1.json")}
