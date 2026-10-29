# Mamba内部状态机制：最终证据与层替换决定


**本轮已完成，不追加训练。** GENERIC_HEAD_GAIN；SSM_INTERNAL_CARRY_NOT_SUPPORTED；EXTERNAL_NOT_TESTED_SOURCE_VALIDATION_GATE；NOVELTY_NOT_YET_ESTABLISHED。

## 实际执行与证据可靠性


P1完成8次GRU-B对照，P2按计划8次Carry/Bypass；实际新增神经启动16、完成16、失败0、条件未启动8，成功更新8975。新Ridge拟合0、真实数据调试optimizer0、完整模型合成optimizer0、outer评估0。旧权重/scaler/预测只按同split/seed认证复用。

执行锁SHA256 `dd8bde3e6de928bd95b758b55fdad4ed760cc96f3dadec2712d9c1ccd32dba20`。125个冻结源码、原数据/划分/scaler引用、初始化、预算与指标定义未改。P0和新模型结果分开，不把准备/工程检查当正式效果。全部权重、逐电池预测/标签/mask、训练历史与恢复状态本地留存。

## 排除的解释与未排除的原因


P0原主表复算差0。MATR有72/128个source无监督query，但原test实际评分点均在source已观测dense范围和最近受训query覆盖中，超出最大受训query点数0；不能用72个节点直接解释旧MATR失败。旧Flow的传播路线约89%对称绝对敏感度，只能排除该冻结探针中纯显式time旁路的描述，不能证明真实SSM必要或物理因果。

优化、函数类、末token接口、观测/缺失模式和未知未来条件等仍未完全分离；没有相应控制就不指定唯一失效原因。

## P1：实际匹配结果


主指标为native SOH MAE（0.01=1个百分点），按电池→协议组→G→seed平均风险；不集成预测。预算A/B分别比较；far支持人口可能更少，另有固定B_joint同电池比较。

| 模型 | Full MAE | Near MAE | Far MAE | Full RMSE |
| --- | --- | --- | --- | --- |
| HierMamba_Direct_B | 0.0389157865 | 0.0148345905 | 0.0684270923 | 0.045342011 |
| HierMamba_Flow_B | 0.018527707 | 0.0114445901 | 0.0263439405 | 0.0222819915 |
| HierGRU_Direct_B | 0.0211627517 | 0.0117700653 | 0.0326126166 | 0.0250203578 |
| HierGRU_Flow_B | 0.0197482759 | 0.011643528 | 0.0280168179 | 0.0235321127 |
| Ridge_RAW_B | 0.0213540378 | 0.0121783355 | 0.0278616698 | 0.0253632928 |
| Ridge_S_B | 0.0340351187 | 0.0134842165 | 0.0516392988 | 0.04161335 |

| 对照 | 同电池窗口 | 绝对收益 | 相对收益 | 改善电池比例 | 改善组比例 | 电池/组 |
| --- | --- | --- | --- | --- | --- | --- |
| HierMamba_Flow_B - HierGRU_Flow_B | full | 0.0008823947 | 0.042087515 | 0.55 | 0.588235294 | 40/17 |
| HierMamba_Flow_B - HierGRU_Flow_B | near | 0.000112486536 | 0.00874192052 | 0.5 | 0.705882353 | 40/17 |
| HierMamba_Flow_B - HierGRU_Flow_B | far | 0.00167287735 | 0.0597097556 | 0.45 | 0.470588235 | 40/17 |

B预算head收益交互及2000次配对组bootstrap：

```json
[
  {
    "bootstrap_ci95": [
      0.011714956690113734,
      0.026299765250112767
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.019745624349310372,
      "42": 0.01820158307773241
    },
    "by_split": {
      "G1": 0.0337445170624972,
      "G2": 0.004202690364545583
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.018973603713521386,
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 18,
    "window": "full"
  },
  {
    "bootstrap_ci95": [
      0.0015607246196441995,
      0.00504691810850783
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.003466389197270223,
      "42": 0.003060536851811905
    },
    "by_split": {
      "G1": 0.00623615695011326,
      "G2": 0.0002907690989688641
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.003263463024541063,
    "paired_batteries": 57,
    "points": 5202,
    "population": "all",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 18,
    "window": "near"
  },
  {
    "bootstrap_ci95": [
      0.013213171945282364,
      0.026021850022663034
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.0189218654005818,
      "42": 0.01925037137908664
    },
    "by_split": {
      "G1": 0.03420921530731251,
      "G2": 0.003963021472355929
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.01908611838983422,
    "paired_batteries": 57,
    "points": 13789,
    "population": "all",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 18,
    "window": "mid"
  },
  {
    "bootstrap_ci95": [
      0.02285447084134792,
      0.050484657045806326
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.036909450181834245,
      "42": 0.03806525595624509
    },
    "by_split": {
      "G1": 0.06607737043474268,
      "G2": 0.008897335703336645
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.037487353069039664,
    "paired_batteries": 40,
    "points": 24492,
    "population": "all",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 17,
    "window": "far"
  },
  {
    "bootstrap_ci95": [
      0.010656376820672329,
      0.02754817828042429
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.020560367488111023,
      "42": 0.017383065770724668
    },
    "by_split": {
      "G1": 0.0346948347036542,
      "G2": 0.0032485985551814894
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.018971716629417847,
    "paired_batteries": 40,
    "points": 39212,
    "population": "B_joint",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 17,
    "window": "full"
  },
  {
    "bootstrap_ci95": [
      0.00048295408384887414,
      0.004407088218895485
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.002808328421312449,
      "42": 0.0019376352919284901
    },
    "by_split": {
      "G1": 0.004792088818029023,
      "G2": -4.6125104788082016e-05
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.0023729818566204704,
    "paired_batteries": 40,
    "points": 3673,
    "population": "B_joint",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 17,
    "window": "near"
  },
  {
    "bootstrap_ci95": [
      0.009381070126194326,
      0.024301662451562456
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.017926430697819743,
      "42": 0.015237580272884948
    },
    "by_split": {
      "G1": 0.03154208560964844,
      "G2": 0.0016219253610562506
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.01658200548535235,
    "paired_batteries": 40,
    "points": 11047,
    "population": "B_joint",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 17,
    "window": "mid"
  },
  {
    "bootstrap_ci95": [
      0.02391926668006461,
      0.0509161104266153
    ],
    "budget": "B",
    "by_seed": {
      "3407": 0.036909450181834245,
      "42": 0.03806525595624509
    },
    "by_split": {
      "G1": 0.06607737043474268,
      "G2": 0.008897335703336645
    },
    "causal_or_pure_capacity_claim": false,
    "definition": "(Mamba_Direct-Mamba_Flow)-(GRU_Direct-GRU_Flow)",
    "interaction": 0.037487353069039664,
    "paired_batteries": 40,
    "points": 24492,
    "population": "B_joint",
    "resamples": 2000,
    "seed": 20261029,
    "seeds_paired_and_averaged_before_resampling": true,
    "source": "ISU_ILCC",
    "status": "COMPLETE",
    "tested_groups": 17,
    "window": "far"
  }
]
```

GRU-B Flow相对其Direct改善6.68%，所以Flow并非Mamba专用增益。Mamba-B Flow总体MAE比GRU-B Flow低6.18%，这条正结果保留；但seed42反而较差、seed3407较好，配对收益95%CI为[-0.000214869,0.002949858]，不能称稳定Mamba特异优势。B的head收益交互0.018973604、CI[0.011714957,0.026299765]为正，是确有的骨干×head预测交互；它大量来自Mamba Direct-B很弱，既不等于Flow最终模型全面优于GRU，也不证明SSM递推因果。

## P2：实际匹配结果


主指标为native SOH MAE（0.01=1个百分点），按电池→协议组→G→seed平均风险；不集成预测。预算A/B分别比较；far支持人口可能更少，另有固定B_joint同电池比较。

| 模型 | Full MAE | Near MAE | Far MAE | Full RMSE |
| --- | --- | --- | --- | --- |
| Mamba_SSMCarry_A | 0.0211005147 | 0.01189388 | 0.0306530082 | 0.0251709786 |
| Mamba_SSMBypass_A | 0.0212210255 | 0.0120434597 | 0.0306073603 | 0.0252475155 |
| HierMamba_Flow_A | 0.0195905632 | 0.0115750424 | 0.0277833116 | 0.0233939577 |
| HierGRU_Flow_A | 0.0190736714 | 0.0115253606 | 0.0274265589 | 0.0230172268 |
| Ridge_RAW_A | 0.0213560591 | 0.0121748357 | 0.0278856192 | 0.025364058 |
| Ridge_S_A | 0.0348108125 | 0.0137922621 | 0.0529037959 | 0.0426336336 |

| 对照 | 同电池窗口 | 绝对收益 | 相对收益 | 改善电池比例 | 改善组比例 | 电池/组 |
| --- | --- | --- | --- | --- | --- | --- |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | full | 0.000468731326 | 0.0202703327 | 0.4 | 0.470588235 | 40/17 |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | near | 0.000277187303 | 0.0205816871 | 0.5 | 0.529411765 | 40/17 |
| Mamba_SSMCarry_A - Mamba_SSMBypass_A | far | -4.56479016e-05 | -0.00149140276 | 0.475 | 0.470588235 | 40/17 |
| Mamba_SSMCarry_A - HierMamba_Flow_A | full | -0.00149004607 | -0.0704006556 | 0.4 | 0.352941176 | 40/17 |
| Mamba_SSMCarry_A - HierMamba_Flow_A | near | -0.000279460975 | -0.0216451534 | 0.45 | 0.411764706 | 40/17 |
| Mamba_SSMCarry_A - HierMamba_Flow_A | far | -0.00286969661 | -0.103288501 | 0.325 | 0.352941176 | 40/17 |
| Mamba_SSMCarry_A - HierGRU_Flow_A | full | -0.00242536072 | -0.11988981 | 0.175 | 0.117647059 | 40/17 |
| Mamba_SSMCarry_A - HierGRU_Flow_A | near | -0.000430438969 | -0.0337333546 | 0.35 | 0.411764706 | 40/17 |
| Mamba_SSMCarry_A - HierGRU_Flow_A | far | -0.00322644925 | -0.117639594 | 0.25 | 0.235294118 | 40/17 |
| Mamba_SSMCarry_A - Ridge_RAW_A | full | 0.000224353067 | 0.00980579996 | 0.475 | 0.470588235 | 40/17 |
| Mamba_SSMCarry_A - Ridge_RAW_A | near | -0.000570825992 | -0.0452330957 | 0.475 | 0.470588235 | 40/17 |
| Mamba_SSMCarry_A - Ridge_RAW_A | far | -0.00276738893 | -0.0992407201 | 0.45 | 0.470588235 | 40/17 |
| Mamba_SSMCarry_A - Ridge_S_A | full | 0.0130642388 | 0.365745135 | 0.725 | 0.705882353 | 40/17 |
| Mamba_SSMCarry_A - Ridge_S_A | near | 0.00127288502 | 0.0880075328 | 0.525 | 0.588235294 | 40/17 |
| Mamba_SSMCarry_A - Ridge_S_A | far | 0.0222507878 | 0.420589626 | 0.825 | 0.823529412 | 40/17 |

实际缓存增量与资源判据分开：

```json
{
  "carry_finding": "SSM_INTERNAL_CARRY_NOT_SUPPORTED",
  "internal_carry_effect": {
    "baseline": "Mamba_SSMBypass_A",
    "baseline_mae": 0.02122102554267194,
    "by_seed": {
      "3407": {
        "baseline_mae": 0.020422045225889796,
        "candidate_mae": 0.020202607263793568,
        "gain_abs": 0.00021943796209622848,
        "gain_rel": 0.010745151118265017
      },
      "42": {
        "baseline_mae": 0.02202000585945408,
        "candidate_mae": 0.021998422047540926,
        "gain_abs": 2.1583811913153395e-05,
        "gain_rel": 0.0009801910158841575
      }
    },
    "by_source": {
      "ISU_ILCC": {
        "baseline_mae": 0.02122102554267194,
        "candidate_mae": 0.021100514655667247,
        "gain_abs": 0.00012051088700469267,
        "gain_rel": 0.005678843690299764
      }
    },
    "by_split": {
      "G1": {
        "baseline_mae": 0.019709592421274964,
        "candidate_mae": 0.018651808805094858,
        "gain_abs": 0.0010577836161801066,
        "gain_rel": 0.05366846729099846
      },
      "G2": {
        "baseline_mae": 0.022732458664068908,
        "candidate_mae": 0.023549220506239636,
        "gain_abs": -0.0008167618421707282,
        "gain_rel": -0.035929322658868744
      }
    },
    "candidate": "Mamba_SSMCarry_A",
    "candidate_mae": 0.021100514655667247,
    "candidate_minus_baseline": -0.00012051088700469267,
    "contrast": "Mamba_SSMCarry_A - Mamba_SSMBypass_A",
    "deterministic_baseline_reused_across_seeds": false,
    "gain_abs": 0.00012051088700469267,
    "gain_rel": 0.005678843690299764,
    "improved_batteries": 26,
    "improved_battery_fraction": 0.45614035087719296,
    "improved_battery_fraction_by_seed": {
      "3407": 0.5087719298245614,
      "42": 0.5087719298245614
    },
    "improved_battery_fraction_by_split": {
      "G1": 0.5172413793103449,
      "G2": 0.39285714285714285
    },
    "improved_group_fraction": 0.5,
    "improved_groups": 9,
    "missing": [],
    "paired_batteries": 57,
    "points": 43483,
    "population": "all",
    "scope": "G",
    "status": "COMPLETE",
    "subset": "all",
    "tested_groups": 18,
    "window": "full"
  },
  "internal_carry_effect_CI": {
    "all_arms_paired": true,
    "baseline": "Mamba_SSMBypass_A",
    "candidate": "Mamba_SSMCarry_A",
    "candidate_minus_baseline_ci95": [
      -0.001611937220313524,
      0.001255976366029018
    ],
    "gain_abs_ci95": [
      -0.001255976366029018,
      0.001611937220313524
    ],
    "gain_rel_ci95": [
      -0.07461620504226796,
      0.06894544112098033
    ],
    "interval_unstable": false,
    "new_blind_test": false,
    "population": "all",
    "resamples": 2000,
    "sampling_unit": "protocol_pair_within_source_G",
    "scope": "G",
    "seed": 20261029,
    "seed_risks_averaged_before_resampling": true,
    "subset": "all",
    "support": [
      {
        "groups": 9,
        "interval_unstable": false,
        "source_dataset": "ISU_ILCC",
        "split": "G1"
      },
      {
        "groups": 9,
        "interval_unstable": false,
        "source_dataset": "ISU_ILCC",
        "split": "G2"
      }
    ],
    "training_selection_uncertainty_included": false,
    "window": "full"
  },
  "strongest_matching_reference": "HierGRU_Flow_A",
  "development_resource_pass": false,
  "strongest_reference_resource": {
    "CI_is_gate": false,
    "baseline": "HierGRU_Flow_A",
    "bootstrap": {
      "all_arms_paired": true,
      "baseline": "HierGRU_Flow_A",
      "candidate": "Mamba_SSMCarry_A",
      "candidate_minus_baseline_ci95": [
        5.508247921569515e-05,
        0.004152879971870335
      ],
      "gain_abs_ci95": [
        -0.004152879971870335,
        -5.508247921569515e-05
      ],
      "gain_rel_ci95": [
        -0.20101427902926905,
        -0.002971262389474486
      ],
      "interval_unstable": false,
      "new_blind_test": false,
      "population": "all",
      "resamples": 2000,
      "sampling_unit": "protocol_pair_within_source_G",
      "scope": "G",
      "seed": 20261029,
      "seed_risks_averaged_before_resampling": true,
      "subset": "all",
      "support": [
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G1"
        },
        {
          "groups": 9,
          "interval_unstable": false,
          "source_dataset": "ISU_ILCC",
          "split": "G2"
        }
      ],
      "training_selection_uncertainty_included": false,
      "window": "full"
    },
    "candidate": "Mamba_SSMCarry_A",
    "full": {
      "baseline": "HierGRU_Flow_A",
      "baseline_mae": 0.019073671421851773,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.019330985735741227,
          "candidate_mae": 0.020202607263793568,
          "gain_abs": -0.0008716215280523409,
          "gain_rel": -0.04508934722561987
        },
        "42": {
          "baseline_mae": 0.01881635710796232,
          "candidate_mae": 0.021998422047540926,
          "gain_abs": -0.0031820649395786077,
          "gain_rel": -0.16911163629181372
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.019073671421851773,
          "candidate_mae": 0.021100514655667247,
          "gain_abs": -0.0020268432338154743,
          "gain_rel": -0.10626392732619999
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.01724063527189111,
          "candidate_mae": 0.018651808805094858,
          "gain_abs": -0.0014111735332037467,
          "gain_rel": -0.08185159716849322
        },
        "G2": {
          "baseline_mae": 0.020906707571812434,
          "candidate_mae": 0.023549220506239636,
          "gain_abs": -0.002642512934427202,
          "gain_rel": -0.12639546066019416
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.021100514655667247,
      "candidate_minus_baseline": 0.0020268432338154743,
      "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
      "deterministic_baseline_reused_across_seeds": false,
      "gain_abs": -0.0020268432338154743,
      "gain_rel": -0.10626392732619999,
      "improved_batteries": 14,
      "improved_battery_fraction": 0.24561403508771928,
      "improved_battery_fraction_by_seed": {
        "3407": 0.38596491228070173,
        "42": 0.2631578947368421
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.3103448275862069,
        "G2": 0.17857142857142858
      },
      "improved_group_fraction": 0.2222222222222222,
      "improved_groups": 4,
      "missing": [],
      "paired_batteries": 57,
      "points": 43483,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "full"
    },
    "gates": {
      "full_absolute_gain_at_least_0_0005": false,
      "full_relative_gain_at_least_2_percent": false,
      "near_worsening_at_most_5_percent": true,
      "positive_each_split_and_seed_overall": false,
      "protocol_group_improvement_at_least_0_60": false
    },
    "near": {
      "baseline": "HierGRU_Flow_A",
      "baseline_mae": 0.011525360554255366,
      "by_seed": {
        "3407": {
          "baseline_mae": 0.011468021146663314,
          "candidate_mae": 0.011860374253947384,
          "gain_abs": -0.0003923531072840703,
          "gain_rel": -0.03421279942426926
        },
        "42": {
          "baseline_mae": 0.011582699961847416,
          "candidate_mae": 0.011927385678473016,
          "gain_abs": -0.00034468571662559996,
          "gain_rel": -0.029758667474852153
        }
      },
      "by_source": {
        "ISU_ILCC": {
          "baseline_mae": 0.011525360554255366,
          "candidate_mae": 0.0118938799662102,
          "gain_abs": -0.00036851941195483427,
          "gain_rel": -0.03197465365357012
        }
      },
      "by_split": {
        "G1": {
          "baseline_mae": 0.009282296444062896,
          "candidate_mae": 0.009770616664499172,
          "gain_abs": -0.0004883202204362756,
          "gain_rel": -0.052607695022346856
        },
        "G2": {
          "baseline_mae": 0.013768424664447835,
          "candidate_mae": 0.014017143267921226,
          "gain_abs": -0.00024871860347339125,
          "gain_rel": -0.018064419825430028
        }
      },
      "candidate": "Mamba_SSMCarry_A",
      "candidate_mae": 0.0118938799662102,
      "candidate_minus_baseline": 0.00036851941195483427,
      "contrast": "Mamba_SSMCarry_A - HierGRU_Flow_A",
      "deterministic_baseline_reused_across_seeds": false,
      "gain_abs": -0.00036851941195483427,
      "gain_rel": -0.03197465365357012,
      "improved_batteries": 21,
      "improved_battery_fraction": 0.3684210526315789,
      "improved_battery_fraction_by_seed": {
        "3407": 0.42105263157894735,
        "42": 0.43859649122807015
      },
      "improved_battery_fraction_by_split": {
        "G1": 0.4482758620689655,
        "G2": 0.2857142857142857
      },
      "improved_group_fraction": 0.3333333333333333,
      "improved_groups": 6,
      "missing": [],
      "paired_batteries": 57,
      "points": 5202,
      "population": "all",
      "scope": "G",
      "status": "COMPLETE",
      "subset": "all",
      "tested_groups": 18,
      "window": "near"
    },
    "pass": false,
    "reference_family_registered_before_training": true,
    "status": "NO_GO"
  }
}
```

## P3准入与第二来源边界


P3准入=NOT_APPROVED。只使用选中source-validation，在每G先平均两seed，Carry相对Bypass及旧pooled Flow full方向正且near恶化≤5%。第6节资源门槛另报，没有test路由。

| 源验证条件 | 结果 |
| --- | --- |
| HierMamba_Flow_A/G1/full_direction | False |
| HierMamba_Flow_A/G1/near_at_most_5_percent | True |
| HierMamba_Flow_A/G2/full_direction | False |
| HierMamba_Flow_A/G2/near_at_most_5_percent | True |
| Mamba_SSMBypass_A/G1/full_direction | True |
| Mamba_SSMBypass_A/G1/near_at_most_5_percent | True |
| Mamba_SSMBypass_A/G2/full_direction | True |
| Mamba_SSMBypass_A/G2/near_at_most_5_percent | True |

未通过源验证门槛，MATR新增训练0；上一轮旧Flow的MATR负结果保留，但不伪称本轮Carry已完成外部检验。

## 内部机制：能证明的三件事


1. 实际S100是8×16×16矩阵记忆，由最后history层同次Delta/x/B/C产生；本轮改变的是显式终态到未来头的接口。Bypass仍完整保留观测阶段SSM递推，pooled z也含记忆，所以这不是no-SSM实验。

2. 固定每head衰减率和C100时，`(S(t)-Sinit)C100=(1-exp(-Lambda*t))*[(Sinf-Sinit)C100]`。完整2048状态对未来增量至多可见128个数、最多8个指数模式；非线性g和显式time的完整SOH函数不受八指数函数类直接限制。S100C100恰是末token门控/RMSNorm前读出扣除D*x；Carry即使获益仍未排除未池化末token接口优势。

3. 状态流收缩不等于锚定增量遗忘初态误差。固定其余context，g之前64维特征对delta Sinit的变化为`W*(exp(-Lambda*t)-1)*deltaSinit*C100`，长时不趋0；最终非线性SOH只可给条件Lipschitz上界。正scale与A_log的乘积关联亦不足以识别物理同谱。

以上是对当前代码的代数/可观测性边界，不是原创物理定律。详细证明与实际替换层见 [理论层地图](SSM_MECHANISM_AND_LAYER_MAP.md)、[独立稳定性审阅](STATE_OBSERVABILITY_AND_STABILITY_REVIEW.md)。

## 具体可以改哪里，以及进入条件


| 位置 | 当前已知限制 | 下一轮必要证据 |
| --- | --- | --- |
| 最后SSM的C100/共享out_proj读出 | 固定投影使大量state方向不可见 | 先有稳定Carry增量及可定位读出失配，再比较同容量query条件读出；不能仅扩大state |
| history pooling到未来初态接口 | Carry也可能只补充末token特征 | 先加独立立项的同信息末token/pre-gate控制，排除未池化接口解释 |
| A_log与正时间校准 | 共享参数不等于物理速率识别，state增量误差不收缩 | 先有源验证可重复的时距失配及同函数类控制，再谈谱/传播约束 |
| Delta/B写入与mask更新 | 旧合同缺失槽仍会更新；老化调Delta已有先例 | 先证明支持模式引起的可重复错误，另设独立matched control；本轮未改 |

这些是可证伪的层替换位置和进入条件，不是已验证应当添加的模块，也不授权本轮继续训练。

本轮没有分别隔离rank1平衡态、八模式时间基、固定C100、状态尺度和优化；数学上存在这些限制，不等于已经证明它们造成负增益。不能在看到结果后挑一个当成唯一新故事。

## 选中权重的独立工程复核


P2八个选中模型共120/120工程检查通过；只用source-train固定index0、CPU FP32，不加载验证/测试输入或标签。真实S100与串行递推、C/D逐token读出、32项query对照、FP64组合与full/contracted等价都通过固定容差。Carry四个模型的actual_state100直接梯度均有限非零，Bypass四个均为None；Lambda/C100/A_log梯度亦有限非零。共8次无标签backward、0 optimizer，说明当前支路已接通且可微，不能把微弱不稳定预测增量解释为支路未参与。

该补充协议文件在P2启动后、任何该项审计前锁定，时间偏差原样披露；其内容重复冻结测试性质，不改模型、选模或P3条件。它不是训练前统计预登记。详见 [训练后状态工程审计](TRAINED_STATE_ENGINEERING_AUDIT_REPORT.md)。旧一轮39/40检查及其1项FAIL仍保留为独立历史范围，未被新120项检查覆盖。

## 主要决定、风险与置信度


**不支持把本轮显式SSM终态接口晋级为稳定收益机制；停止该候选，保留通用Flow和全部反例。先证明哪类可观测信息被pooling/读出丢失，再决定网络替换。**

优势：明确内部state身份、真同初值同容量对照、GRU-B补齐、无未来输入与完整支持、源验证准入和负结果保留。风险：两seed/少组/开发暴露、固定投影与联合优化混杂、未知未来条件、缺乏独立物理标签与现代强基线新训练。

执行和固定表复算的置信度由独立审计确定；代数在所列条件下置信度高；物理因果、唯一隐状态及算法原创性未建立。旧1/40严格查询容差失败原样保留。补充训练后工程审计文件晚于P2启动，明确为审计前协议，不冒称P2训练前预登记；它不改变模型/P3门槛或训练预算。

拓展思考：先区分“使用了缓存”“缓存有额外预测价值”“该价值依赖递推”“新方法足够强”，这四件事不能互相替代。

你可能想知道：本轮没有自动改Mamba3、state rank、loss、标签或metadata，也没有outer。
