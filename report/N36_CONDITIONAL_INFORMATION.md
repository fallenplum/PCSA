# N36 P1 条件信息筛选

{
  "status": "NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE",
  "hypotheses": {
    "H1": {
      "status": "NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE",
      "support": []
    },
    "H2": {
      "status": "NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE",
      "support": []
    },
    "H3": {
      "status": "NO_STABLE_INCREMENT_IN_CURRENT_PIPELINE",
      "support": []
    }
  },
  "fit_count": 768,
  "wall_seconds": 34.9661910533905,
  "gate_note": "All four task CVs must pass; within each, the three test-fold domain sets are disjoint. Tasks repeat domains, not 12 independent environments.",
  "interpretation": "Failure is not absence of mutual information; ridge extrapolation/tree capacity are limited; negative R2 retained."
}

768为真实独立训练的CPU回归器次数，不是768个新域。Grouped folds内各自StandardScaler，只用source-train未来delta作监督；每任务holdout域集互斥，四任务仍共享域。Ridge保留负R²；HGB固定25iterations/7leaves，没有根据inner误差修改。严格门禁要求同一固定probe、至少两τ、三fold、全部四任务和错配对照稳定改善，因而允许局部正信号存在但仍不晋级。

P4冻结probe追加公共SOH、真实selected/private/fused与random/错配；private错配保留SOH对应。encoder已看过所有source-train域，不能把P4 readout的grouped结果当encoder未见域验证。
