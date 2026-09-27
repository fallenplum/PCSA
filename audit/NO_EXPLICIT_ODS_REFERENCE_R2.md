# NoExplicitODS Structural Reference R2

状态：**PASS**（R3 reference audit）。

## 固定语义

NoExplicitODS 保留 backbone latent、z_t / z_t-z_1 / z_t-z_(t-1) 三段 latent 输入、conditioned temporal blocks、StagePyramid、DualCoordinate 和 current-SOH decoder anchor；只关闭显式 11D ODS modulation、summary 和 pattern path。

## 单元检查

- pattern_off: `True`
- state_modulation_scope_none: `True`
- state_mode_off: `True`
- state_summary_mode_off: `True`
- summary_slot_false: `True`
- conditioned_blocks_retained: `True`
- latent_delta_mode_both: `True`
- stage_pooling_pyramid: `True`
- dual_coordinate_head_retained: `True`
- state_perturbation_no_output_effect: `True`
- state_branch_condition_frozen: `True`
- state_branch_no_grad: `True`
- current_soh_anchor_retained: `True`

state perturbation test uses the same latent/physical inputs and current-SOH baseline; only state_override is changed.
Outer test remains sealed. The audit is a structural reference gate, not a mechanism gain claim.
