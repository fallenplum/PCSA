"""Fixed 100-unit registry, native budgets and source-only execution lock."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
import argparse
import json

from . import common as c
from . import data
from .bmf_ic2ml import official_config as battery_config
from .cp_transformer import official_config as cp_config
from scripts.self_reference_selection.train import configuration as original_flow_config

REUSE_FOLDS = ("HUST", "RWTH", "ISU_ILCC", "MATR")


def unit_name(arm, fold, seed):
    return arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed)


def registered_units():
    """Interleave architectures within each fixed fold and fitted seed."""
    result = []
    for seed in c.SEEDS:
        for fold in c.FOLDS:
            for arm in c.ARMS:
                reuse = arm in c.FLOW_ARMS and fold in REUSE_FOLDS
                result.append(dict(name=unit_name(arm, fold, seed), arm=arm, fold=fold,
                    seed=seed, action="reuse" if reuse else "new_train", reuse=reuse))
    assert len(result) == 100 and len({unit["name"] for unit in result}) == 100
    assert Counter(unit["action"] for unit in result) == dict(new_train=84, reuse=16)
    return result


def configurations(microbatch=128):
    """One declared training configuration per architecture across every fold."""
    if microbatch not in (8, 128):
        raise ValueError("ONLY_REGISTERED_NATIVE_MICROBATCH_8_OR_128_BEFORE_LOCK")
    result = {}
    for arm in c.FLOW_ARMS:
        config = original_flow_config("SR-111")
        config.update(loss_arm="SR-111" if arm == "SR-111" else "BOTH",
            effective_batch=32, microbatch=8, train_epochs=None,
            stopping_budget_unit="successful_optimizer_updates",
            max_successful_updates=4000, gradient_clip=1.0,
            main_cutoff=100, auxiliary_cutoffs=[40, 60, 80],
            auxiliary_cutoff_weight=0.25, initial_state_eligible_for_selection=False,
            native_auxiliary_objectives=[], all_original_parameters_trainable=True,
            initialization="authenticated_original_untrained_Linux_PM16_public_parameters")
        result[arm] = config
    for arm, official in (("BatteryMFormer-VIQ", battery_config("BatteryMFormer")),
                           ("IC2ML-VIQ", battery_config("IC2ML")),
                           ("CPTransformer-VIQ", cp_config())):
        config = dict(optimizer=official["optimizer"], learning_rate=official["learning_rate"],
            betas=[0.9, 0.999], eps=1e-8, weight_decay=official.get("weight_decay", 0.0),
            effective_batch=official["global_batch_size"],
            microbatch=microbatch,
            train_epochs=official["train_epochs"], patience=official["patience"],
            precision="FP16" if arm == "BatteryMFormer-VIQ" else "FP32",
            scheduler="none" if arm == "IC2ML-VIQ" else "constant",
            gradient_clip=None, main_cutoff=100, auxiliary_cutoffs=[],
            source_selection="full_K100_native_point_weighted_MAPE",
            checkpoint_tie_tolerance=1e-12, initial_state_eligible_for_selection=False,
            public_future_weight=1.0, public_anchor_weight=1.0,
            query_loss_scale="native_soh", anchor_loss_scale="native_soh",
            least_epochs=int(official.get("least_epochs", 0)),
            warmup_epochs_declared_by_official_config=int(official.get("warmup_epochs", 0)),
            warmup_applied=False, official_model_config=deepcopy(official),
            full_effective_batch_denominators=True)
        if arm == "BatteryMFormer-VIQ":
            config["native_auxiliary_objectives"] = [
                dict(name="future_query_recovery", weight=100.0,
                    support="same_128_legal_source_query_mask", scale="native_soh"),
                dict(name="memory_alignment", weight=10.0,
                    support="source_samples_with_at_least_one_legal_future_query")]
        elif arm == "IC2ML-VIQ":
            config["native_auxiliary_objectives"] = [
                dict(name="historical_soh", weight=1.0,
                    support="prefix_capacity_state1_and_observed_input_record", scale="native_soh"),
                dict(name="official_provided_record_remaining_life", weight=0.5,
                    support="fixed_428_coordinate_certified_official_scalar_with_confirmed_capacity_ratio_le_0p8",
                    scale="float32((official_life-100)/100)", source_train_only=True)]
        else:
            config["native_auxiliary_objectives"] = []
        result[arm] = config
    assert result["BatteryMFormer-VIQ"]["effective_batch"] == 256
    assert result["IC2ML-VIQ"]["effective_batch"] == 128
    assert result["CPTransformer-VIQ"]["effective_batch"] == 256
    return result


def specification(microbatch=128):
    return dict(stage=c.STAGE, version="1.0", status="FIXED_PRETRAINING_PROTOCOL",
        cohort=dict(batteries=576, domains=data.DOMAIN_COUNTS,
            fold_order=list(c.FOLDS), source_domains_per_fold=9,
            original_ordered_splits_sha256=data.SPLIT_SHAS,
            optimization_seeds=list(c.SEEDS), cohort_or_splits_redrawn=False),
        inputs=dict(allowed=["first100_physical_VIQ_after_frozen_source_scaling", "point_mask"],
            provided_records_not_certified_physical_cycles=True,
            ground_truth_SOH_or_anchor_supplied_as_input=False,
            metadata_or_future_length_supplied_as_input=False,
            upstream_static_capacity_threshold_phase_mask_disclosure_retained=True,
            raw_view="existing_source_train_channel_affine_scaler",
            reference_view="own_early20_Q_span_then_valid_source_train_reference_scaler;fallback_N_equals_R",
            legacy_processed_SOH_and_V1_1_support_unchanged=True),
        predictions=dict(query_records=c.QUERY.tolist(), fixed_query_count=128,
            dense_score_records=5000, anchor_record=100,
            all_query_rows_preserved_including_without_source_supervision=True,
            encoder_predicted_anchor=True, output_clipping=False),
        configurations=configurations(microbatch), units=registered_units(),
        training=dict(new_fits=84, reused_units=16, main_units=100,
            new_flow_fits=24, max_new_flow_successful_updates=96000,
            new_native_fits=60, native_epoch_caps={arm:configurations(microbatch)[arm]["train_epochs"] for arm in c.NATIVE_ARMS},
            reused_flow_only=list(REUSE_FOLDS), native_prefix=100,
            source_selection="K100_native_point_weighted_MAPE",
            update0_checkpoint_candidate=False,
            source_inputs_scaler_statistics_only=True,
            source_auxiliary_roles="train_only", target_use_gate="ALL_84_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED",
            additional_seeds_or_hyperparameter_search=False),
        statistics=dict(primary="ten_domain_equal_weight_battery_MAPE",
            fitted_seed_aggregation="mean_same_battery_risk_across_3407_2024_before_domain_means",
            additional_metrics=["native_MAE", "native_RMSE", "battery_equal_MAPE", "native_point_weighted_MAPE"],
            breakdowns=["domain", "seed", "original_six_horizon_windows", "same_battery_near_far", "source_train_supervised_vs_unsupervised_horizons"],
            source_supervision_partition="fold_source_train_legal_128_query_mask;not_from_heldout_support",
            source_supervision_manifest="results/" + c.STAGE + "/SOURCE_QUERY_ANCHOR_SUPPORT.json",
            battery_bootstrap=dict(replicates=10000, random_seed=20261107,
                pairing="same_battery_two_fitted_seed_risk_mean", strata="fixed_ten_domains"),
            primary_comparisons=[dict(reference=arm, candidate="SR-111") for arm in c.ARMS if arm != "SR-111"],
            all_domains_historically_exposed=True, independent_blind_source_claim=False,
            intervals_exclude_complete_training_randomness_and_historical_research_search=True,
            small_domain_caution=dict(CALCE=5, UL_PUR=2)),
        disclosure=dict(official_models="VIQ-only_trajectory_adaptations_of_pinned_author_architectures",
            same_deployment_information_and_main_label_support=True,
            architecture_native_budgets_and_source_auxiliaries_differ=True,
            old_SOH_or_different_curve_protocol_results_excluded_from_main_table=True,
            fixed_sixteen_flow_results_require_checkpoint_and_data_identity_authentication=True,
            public_artifacts_exclude_private_battery_data_weights_predictions_credentials_and_absolute_paths=True))


def prepare_protocol(microbatch=128):
    value = specification(microbatch)
    if (c.REPORT / "EXPERIMENT_LOCK.json").exists():
        if not c.SPEC.exists() or c.read(c.SPEC) != value:
            raise RuntimeError("CANNOT_CHANGE_SPEC_AFTER_EXECUTION_LOCK")
        return value
    c.write(c.SPEC, value)
    task = """# SR-111 与强基线的十来源 VIQ-only 固定实验协议

## 本轮任务

在既有 576 块锂离子电池及原十折有序 LODO 划分上，比较 SR-111、Vanilla Mamba2-Flow、BatteryMFormer-VIQ、IC2ML-VIQ 与 CPTransformer-VIQ。输入为前 100 条提供记录 VIQ 和 point mask。标签、V1.1 观测支持、原 scaler、128 个 query 及 dense 评分坐标保持冻结。

五模型乘十折乘两种子共 100 个主评价单元。原四折 HUST、RWTH、ISU_ILCC、MATR 的两种 Flow 各复用两种子，合计 16 个。其余 84 个单元新增训练。原权重必须同时通过 checkpoint、输入、标签、mask、初始化、训练协议及 source 选模身份认证。

## 训练与监督

三种原生基线的每次前向 microbatch 固定为 128。BatteryMFormer 与 CPTransformer 的有效 batch 为 256，IC2ML 为 128。该设置在首次正式更新前通过 A6000 上的固定 source 样本验收，保留原生 BatchNorm 批大小。PM16 与 SR 的 microbatch 保持原来的 8。有效 batch、优化器和 epoch 上限保持各自登记值。

两种 Flow 从原认证未训练公共初始化开始，端到端最多 4000 次成功更新，BOTH K100 加 K40/K60/K80 轮换辅助，原训练批次、损失分母和早停逻辑保持固定。新 Flow 共 24 次，成功更新上限 96000。

BatteryMFormer 采用 AdamW、学习率 1.5e-4、全局 batch 256、FP16、300 epoch 上限和 patience 30。恢复与 memory alignment 辅助分别为 100 和 10。constant 调度下未启用官方配置中的 warmup 数值。

IC2ML 采用 Adam、学习率 1e-4、全局 batch 128、FP32、2000 epoch 上限和 patience 100。源历史 SOH 辅助权重为 1，官方 provided-record remaining-life 辅助权重为 0.5。该标量辅助仅对冻结规则下 428 块证据一致电池在各折 source-train 启用，单位为 100 条记录。其他电池继续保留主轨迹和合法历史监督。

CPTransformer 采用 Adam、学习率 5e-5、全局 batch 256、FP32、100 epoch 上限和 patience 5。native 模型均固定 K100，无辅助前缀。全局有效 batch 与 microbatch 分开登记。native 模型保留原生 source-only 辅助目标，主监督和部署信息预算相同。

所有模型均按原 K100 source-validation native point-weighted MAPE 选模，update 0 不入选。目标域评分仅在全部 84 个新训练与 16 个复用 source 选择封存后统一执行。任何新增辅助标签均不作为部署输入。

## 评价

主指标先平均同一电池的两个已拟合种子风险，再取域内电池均值，最后对十域等权。同步报告 native MAE、RMSE、电池等权 MAPE、point-weighted MAPE、逐域逐种子、原六窗口、同电池近远端，以及按本折 source-train 固定监督覆盖定义的有监督与无监督时距分项。

所有 128 个输出保留。source 监督缺口已经登记，不能依目标域支持删 query 或调整训练。全部十来源已有研发曝光。CALCE 仅 5 块、UL_PUR 仅 2 块，其等域权重须与电池权重结果并列解释。

## 保存与执行边界

新工件全部写入 E 盘本工作树。旧数据与历史研究目录只读。checkpoint、逐电池预测、标签、mask、私有定位和恢复日志留在私有目录。公开代码、固定配置、哈希摘要与脱敏聚合结果。

完成全部 source 训练、恢复和选择封存，再统一评分与独立数组复算。保留失败尝试、恢复更新、负向来源与近远端交换。不能将准备完成或部分训练当成本轮完成。
"""
    c.TASK.parent.mkdir(parents=True, exist_ok=True)
    c.TASK.write_text(task, encoding="utf-8", newline="\n")
    return value


def _relative_file(value):
    path = Path(value)
    if not path.is_absolute():
        path = c.ROOT / path
    path = path.resolve()
    if not path.is_relative_to(c.ROOT.resolve()) or not path.is_file():
        raise ValueError("EXECUTION_LOCK_REQUIRES_EXISTING_REPOSITORY_FILE")
    return path, path.relative_to(c.ROOT).as_posix()


def freeze_execution_lock(*, code_paths, artifact_paths, acceptance_path, extra=None):
    """Seal only after the caller has supplied all implementation certificates."""
    spec = c.read(c.SPEC)
    if spec != specification(spec["configurations"]["BatteryMFormer-VIQ"]["microbatch"]):
        raise RuntimeError("SPEC_DOES_NOT_MATCH_FIXED_REGISTRATION")
    acceptance, acceptance_relative = _relative_file(acceptance_path)
    certificate = c.read(acceptance)
    if certificate.get("passed") is not True and certificate.get("status") not in (
            "PASS", "PASSED", "ACCEPTED", "IMPLEMENTATION_ACCEPTANCE_PASSED"):
        raise RuntimeError("ENGINEERING_ACCEPTANCE_REQUIRED_BEFORE_EXECUTION_LOCK")
    ready = c.read(c.PUBLIC / "SOURCE_DATA_DELIVERY_VERIFIED.json")
    if ready["status"] != "SOURCE_DATA_DELIVERY_VERIFIED" or ready["source_packs"] != 20:
        raise RuntimeError("TWENTY_SOURCE_DATA_PACKS_REQUIRED")
    codes = {relative:c.sha(path) for path,relative in map(_relative_file, code_paths)}
    required_artifacts = [c.SPEC, c.TASK, acceptance, c.PUBLIC / "SOURCE_DATA_DELIVERY_VERIFIED.json",
        c.PUBLIC / "SOURCE_DATA_PREPARATION.json", c.PUBLIC / "SOURCE_QUERY_ANCHOR_SUPPORT.json",
        c.PUBLIC / "SOURCE_AUX_LIFE_CONTRACT.json", c.PUBLIC / "INPUT_STATISTICS_REPLAY.json"]
    artifacts = {relative:c.sha(path) for path,relative in map(_relative_file,
        list(artifact_paths) + required_artifacts)}
    if not codes or "scripts/viq10lodo/protocol.py" not in codes:
        raise RuntimeError("PROTOCOL_AND_TRAINING_CODE_IDENTITIES_REQUIRED")
    if extra is not None:
        # All extra fields are public. Reject accidental private locators.
        serialized = json.dumps(extra, ensure_ascii=False)
        if ":\\" in serialized or ":/" in serialized:
            raise ValueError("PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_LOCK_EXTRA")
    lock = dict(status="SOURCE_ONLY_EXECUTION_LOCKED", stage=c.STAGE,
        units=spec["units"], new_fits=84, reused_units=16, main_units=100,
        max_new_flow_successful_updates=96000,
        configurations=spec["configurations"], code_sha256=codes, artifact_sha256=artifacts,
        engineering_acceptance_path=acceptance_relative,
        source_selection_only_before_heldout_evaluation=True,
        target_gate="ALL_84_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED",
        extra={} if extra is None else extra)
    path = c.REPORT / "EXPERIMENT_LOCK.json"
    if path.exists() and c.read(path) != lock:
        raise RuntimeError("EXECUTION_LOCK_ALREADY_EXISTS_WITH_DIFFERENT_IDENTITY")
    c.write(path, lock)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--microbatch", type=int, choices=(8, 128), default=128)
    args = parser.parse_args()
    if args.prepare:
        result = prepare_protocol(args.microbatch)
        print("FIXED_PROTOCOL_READY", len(result["units"]), "units", flush=True)
