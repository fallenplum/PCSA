# N36 P2 配对筛选

| cell | name | status | fits | MAPE_percent | gain_vs_A0_pp | active_params |
|---|---|---|---|---|---|---|
| A0 | EXACT_SADT_RAW | COMPLETE | 4 | 3.195019 | 0.000000 | 690784 |
| A1 | SOH_ONLY_MATCHED | COMPLETE | 4 | 2.939426 | 0.255593 | 690784 |
| A2 | SOH_DELTA_ONLY | COMPLETE | 4 | 2.717899 | 0.477120 | 686336 |
| A3 | SOH_CONTEXT_ONLY | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A4 | SOH_DELTA_CONTEXT_JOINT | COMPLETE | 4 | 2.964047 | 0.230972 | 686336 |
| A5 | JOINT_DELTA_SHUFFLED | COMPLETE | 4 | 2.957133 | 0.237886 | 686336 |
| A6 | JOINT_CONTEXT_SHUFFLED | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A7 | JOINT_DELTA_NULL | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A8 | JOINT_CONTEXT_NULL | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A9 | JOINT_DELTA_DUPLICATE | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A10 | JOINT_CONTEXT_DUPLICATE | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A11 | SINGLE_PATH_CONCAT_MATCHED | COMPLETE | 4 | 2.968849 | 0.226170 | 666848 |
| A12 | SINGLE_PATH_STAT_MLP_MATCHED | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A13 | JOINT_CONTEXT_MEAN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A14 | JOINT_DELTA_CYCLE_ORDER_BROKEN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |
| A15 | JOINT_DELTA_ALIGNMENT_BROKEN | SKIPPED_BY_P1_GATE | 0 | NOT_AVAILABLE | NOT_AVAILABLE | NOT_AVAILABLE |

| candidate | control | pairs | mean_gain_pp | positive_domains | worst_gain_pp | domain_bootstrap_ci_low_pp | domain_bootstrap_ci_high_pp |
|---|---|---|---|---|---|---|---|
| A1 | A0 | 4 | 0.255593 | 2 | -0.960073 | -0.679533 | 1.396092 |
| A2 | A0 | 4 | 0.477120 | 3 | -0.782345 | -0.533082 | 1.838638 |
| A4 | A0 | 4 | 0.230972 | 3 | -0.590710 | -0.366243 | 0.846783 |
| A5 | A0 | 4 | 0.237886 | 3 | -0.420517 | -0.281933 | 0.886494 |
| A11 | A0 | 4 | 0.226170 | 2 | -0.698829 | -0.479472 | 1.072486 |
| A2 | A1 | 4 | 0.221527 | 4 | 0.052617 | 0.075583 | 0.442546 |
| A4 | A1 | 4 | -0.024621 | 3 | -0.792158 | -0.549309 | 0.313290 |
| A4 | A5 | 4 | -0.006914 | 2 | -0.170194 | -0.119342 | 0.114002 |
| A4 | A11 | 4 | 0.004802 | 2 | -0.342669 | -0.229972 | 0.220822 |
| A4 | A2 | 4 | -0.246148 | 3 | -1.349370 | -0.988914 | 0.163898 |

{
  "stage": "P2",
  "hypotheses": [
    {
      "hypothesis": "H1",
      "candidate": "A2",
      "screen_gain": false,
      "all_controls_complete": false,
      "status": "FAIL",
      "comparisons": [
        {
          "candidate": "A2",
          "control": "A1",
          "pairs": 4,
          "mean_gain_pp": 0.22152680818473025,
          "positive_pairs": 4,
          "positive_domains": 4,
          "positive_seed_means": 1,
          "worst_gain_pp": 0.05261703135288309,
          "worst_domain_mean_pp": 0.05261703135288309,
          "domain_bootstrap_ci_low_pp": 0.0755832003184107,
          "domain_bootstrap_ci_high_pp": 0.44254645744972,
          "max_active_capacity_difference_fraction": 0.0064390605456988
        },
        {
          "candidate": "A4",
          "control": "A5",
          "pairs": 4,
          "mean_gain_pp": -0.006914040625515344,
          "positive_pairs": 2,
          "positive_domains": 2,
          "positive_seed_means": 0,
          "worst_gain_pp": -0.1701936098629413,
          "worst_domain_mean_pp": -0.1701936098629413,
          "domain_bootstrap_ci_low_pp": -0.1193416417829026,
          "domain_bootstrap_ci_high_pp": 0.1140019363462681,
          "max_active_capacity_difference_fraction": 0.0
        },
        {
          "candidate": "A4",
          "control": "A7",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        }
      ],
      "baseline": {
        "candidate": "A2",
        "control": "A0",
        "pairs": 4,
        "mean_gain_pp": 0.47711971565310607,
        "positive_pairs": 3,
        "positive_domains": 3,
        "positive_seed_means": 1,
        "worst_gain_pp": -0.7823445382121119,
        "worst_domain_mean_pp": -0.7823445382121119,
        "domain_bootstrap_ci_low_pp": -0.5330820081263432,
        "domain_bootstrap_ci_high_pp": 1.8386381530087128,
        "max_active_capacity_difference_fraction": 0.0064390605456988
      },
      "soh_only": {
        "candidate": "A2",
        "control": "A1",
        "pairs": 4,
        "mean_gain_pp": 0.22152680818473025,
        "positive_pairs": 4,
        "positive_domains": 4,
        "positive_seed_means": 1,
        "worst_gain_pp": 0.05261703135288309,
        "worst_domain_mean_pp": 0.05261703135288309,
        "domain_bootstrap_ci_low_pp": 0.0755832003184107,
        "domain_bootstrap_ci_high_pp": 0.44254645744972,
        "max_active_capacity_difference_fraction": 0.0064390605456988
      },
      "gate_pass": false
    },
    {
      "hypothesis": "H2",
      "candidate": "A3",
      "screen_gain": false,
      "all_controls_complete": false,
      "status": "FAIL",
      "comparisons": [
        {
          "candidate": "A3",
          "control": "A1",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A6",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A8",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A13",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        }
      ],
      "baseline": {
        "candidate": "A3",
        "control": "A0",
        "pairs": 0,
        "mean_gain_pp": null,
        "positive_pairs": 0,
        "positive_domains": 0,
        "positive_seed_means": 0,
        "worst_gain_pp": null,
        "worst_domain_mean_pp": null,
        "domain_bootstrap_ci_low_pp": null,
        "domain_bootstrap_ci_high_pp": null,
        "max_active_capacity_difference_fraction": null
      },
      "soh_only": {
        "candidate": "A3",
        "control": "A1",
        "pairs": 0,
        "mean_gain_pp": null,
        "positive_pairs": 0,
        "positive_domains": 0,
        "positive_seed_means": 0,
        "worst_gain_pp": null,
        "worst_domain_mean_pp": null,
        "domain_bootstrap_ci_low_pp": null,
        "domain_bootstrap_ci_high_pp": null,
        "max_active_capacity_difference_fraction": null
      },
      "gate_pass": false
    },
    {
      "hypothesis": "H3",
      "candidate": "A4",
      "screen_gain": false,
      "all_controls_complete": false,
      "status": "FAIL",
      "comparisons": [
        {
          "candidate": "A4",
          "control": "A2",
          "pairs": 4,
          "mean_gain_pp": -0.2461480856294489,
          "positive_pairs": 3,
          "positive_domains": 3,
          "positive_seed_means": 0,
          "worst_gain_pp": -1.3493699547235325,
          "worst_domain_mean_pp": -1.3493699547235325,
          "domain_bootstrap_ci_low_pp": -0.988913898368694,
          "domain_bootstrap_ci_high_pp": 0.16389794617709352,
          "max_active_capacity_difference_fraction": 0.0
        },
        {
          "candidate": "A4",
          "control": "A3",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A5",
          "pairs": 4,
          "mean_gain_pp": -0.006914040625515344,
          "positive_pairs": 2,
          "positive_domains": 2,
          "positive_seed_means": 0,
          "worst_gain_pp": -0.1701936098629413,
          "worst_domain_mean_pp": -0.1701936098629413,
          "domain_bootstrap_ci_low_pp": -0.1193416417829026,
          "domain_bootstrap_ci_high_pp": 0.1140019363462681,
          "max_active_capacity_difference_fraction": 0.0
        },
        {
          "candidate": "A4",
          "control": "A6",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A7",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A8",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A9",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A10",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A11",
          "pairs": 4,
          "mean_gain_pp": 0.0048016912562671155,
          "positive_pairs": 2,
          "positive_domains": 2,
          "positive_seed_means": 1,
          "worst_gain_pp": -0.3426686058392616,
          "worst_domain_mean_pp": -0.3426686058392616,
          "domain_bootstrap_ci_low_pp": -0.2299717177247399,
          "domain_bootstrap_ci_high_pp": 0.22082199614172732,
          "max_active_capacity_difference_fraction": 0.029224051058112193
        },
        {
          "candidate": "A4",
          "control": "A12",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A13",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A14",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        },
        {
          "candidate": "A4",
          "control": "A15",
          "pairs": 0,
          "mean_gain_pp": null,
          "positive_pairs": 0,
          "positive_domains": 0,
          "positive_seed_means": 0,
          "worst_gain_pp": null,
          "worst_domain_mean_pp": null,
          "domain_bootstrap_ci_low_pp": null,
          "domain_bootstrap_ci_high_pp": null,
          "max_active_capacity_difference_fraction": null
        }
      ],
      "baseline": {
        "candidate": "A4",
        "control": "A0",
        "pairs": 4,
        "mean_gain_pp": 0.23097163002365714,
        "positive_pairs": 3,
        "positive_domains": 3,
        "positive_seed_means": 1,
        "worst_gain_pp": -0.5907103166128826,
        "worst_domain_mean_pp": -0.5907103166128826,
        "domain_bootstrap_ci_low_pp": -0.3662427742529659,
        "domain_bootstrap_ci_high_pp": 0.8467829669437349,
        "max_active_capacity_difference_fraction": 0.0064390605456988
      },
      "soh_only": {
        "candidate": "A4",
        "control": "A1",
        "pairs": 4,
        "mean_gain_pp": -0.024621277444718648,
        "positive_pairs": 3,
        "positive_domains": 3,
        "positive_seed_means": 0,
        "worst_gain_pp": -0.792157801218552,
        "worst_domain_mean_pp": -0.792157801218552,
        "domain_bootstrap_ci_low_pp": -0.5493087286152578,
        "domain_bootstrap_ci_high_pp": 0.31329000065943735,
        "max_active_capacity_difference_fraction": 0.0064390605456988
      },
      "gate_pass": false
    }
  ],
  "selected": [],
  "complete_registered_family": false,
  "exposure": "previously exposed source-internal development"
}
