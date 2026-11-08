"""Fixed four-baseline extension on the original frozen ten-domain study."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

from . import common as c
from . import cpmlp, patch_itransformer, timemixerpp


MICROBATCHES = {"PatchTST-VIQ": 16, "iTransformer-VIQ": 32,
                "CPMLP-VIQ": 16, "TimeMixerPP-VIQ": 1}


def unit_name(arm, fold, seed):
    return arm.replace("-", "_") + "__outer_" + fold + "__seed_" + str(seed)


def registered_units():
    result = [dict(name=unit_name(arm, fold, seed), arm=arm, fold=fold,
                   seed=seed, action="new_train", reuse=False)
              for seed in c.SEEDS for fold in c.FOLDS for arm in c.ARMS]
    if len(result) != 80 or len({unit["name"] for unit in result}) != 80:
        raise RuntimeError("EIGHTY_UNIQUE_EXTENSION_UNITS_REQUIRED")
    return result


def configurations():
    official_configs = {
        "PatchTST-VIQ": patch_itransformer.official_config("PatchTST"),
        "iTransformer-VIQ": patch_itransformer.official_config("iTransformer"),
        "CPMLP-VIQ": cpmlp.official_config(),
        "TimeMixerPP-VIQ": timemixerpp.official_config(),
    }
    result = {}
    for arm in c.ARMS:
        official = official_configs[arm]
        result[arm] = dict(
            optimizer=official["optimizer"], learning_rate=official["learning_rate"],
            betas=[0.9, 0.999], eps=1e-8, weight_decay=official.get("weight_decay", 0.0),
            effective_batch=official["global_batch_size"], microbatch=MICROBATCHES[arm],
            train_epochs=official["train_epochs"], patience=official["patience"], precision="FP32",
            scheduler="constant", gradient_clip=None, main_cutoff=100, auxiliary_cutoffs=[],
            source_selection="full_K100_native_point_weighted_MAPE", checkpoint_tie_tolerance=1e-12,
            initial_state_eligible_for_selection=False, public_future_weight=1.0,
            public_anchor_weight=1.0, query_loss_scale="native_soh", anchor_loss_scale="native_soh",
            least_epochs=5, warmup_epochs_declared_by_official_config=0, warmup_applied=False,
            official_model_config=deepcopy(official), full_effective_batch_denominators=True,
            native_auxiliary_objectives=[], all_original_parameters_trainable=True,
        )
    return result


def specification():
    original = c.read(c.base.SPEC)
    statistics = deepcopy(original["statistics"])
    statistics["primary_comparisons"] = [dict(reference=arm, candidate="SR-111")
        for arm in c.base.ARMS + c.ARMS if arm != "SR-111"]
    statistics["multiple_comparison_control"] = dict(method="Bonferroni", comparisons=8,
        familywise_alpha=0.05, individual_confidence=0.99375,
        bootstrap_quantiles=[0.003125, 0.996875])
    statistics["source_supervision_manifest"] = "results/" + c.base.STAGE + "/SOURCE_QUERY_ANCHOR_SUPPORT.json"
    return dict(
        stage=c.STAGE, version="1.0", status="FIXED_PRETRAINING_PROTOCOL",
        base_stage=c.base.STAGE, base_lock_sha256=c.BASE_LOCK_SHA256,
        cohort=deepcopy(original["cohort"]), inputs=deepcopy(original["inputs"]),
        predictions=deepcopy(original["predictions"]), configurations=configurations(),
        units=registered_units(), statistics=statistics,
        training=dict(new_fits=80, reused_units=0, extension_units=80,
            base_units=100, combined_main_units=180, combined_new_fits=164, combined_reused_units=16,
            source_data_reused_without_rebuilding=True, new_flow_fits=0, new_native_fits=80,
            native_epoch_caps={arm:configurations()[arm]["train_epochs"] for arm in c.ARMS},
            source_selection="K100_native_point_weighted_MAPE", update0_checkpoint_candidate=False,
            source_inputs_scaler_statistics_only=True, native_prefix=100,
            target_use_gate=c.SOURCE_SEAL_STATUS, additional_seeds_or_hyperparameter_search=False),
        disclosure=dict(
            official_models="VIQ_only_trajectory_adaptations_of_pinned_author_architectures",
            same_deployment_information_and_main_label_support=True,
            timemixerpp_budget="explicit_preregistered_SOH_task_adaptation_not_unique_official_budget",
            timemixerpp_fft="single_battery_forward_during_both_training_and_inference",
            native_auxiliary_objectives=[], original_100_units_and_lock_retained=True,
            no_original_checkpoint_replaced_by_extension=True,
            public_artifacts_exclude_private_battery_data_weights_predictions_credentials_and_absolute_paths=True))


def prepare_protocol():
    c.verify_base_lock()
    value = specification()
    if (c.REPORT / "EXPERIMENT_LOCK.json").exists():
        if not c.SPEC.exists() or c.read(c.SPEC) != value:
            raise RuntimeError("CANNOT_CHANGE_EXTENSION_SPEC_AFTER_EXECUTION_LOCK")
        return value
    c.write(c.SPEC, value)
    task = """# 十来源 VIQ-only 四基线扩展固定协议

## 任务与输入

在原 576 块锂离子电池、固定十域 LODO、3407 与 2024 两种子上新增 PatchTST-VIQ、iTransformer-VIQ、CPMLP-VIQ、TimeMixerPP-VIQ。新增 80 个训练单元按种子、折、模型交错排列。保留原 100 个主评价单元，联合形成 180 单元，其中新训练 164 个、原复用 16 个。

完全复用原 source-train 与 source-validation 缓存、scaler、标签、point mask 和观测支持。输入仅为前 100 条提供记录的 VIQ 与 point mask，固定 query 为 101 至 5000 范围内的 128 个记录坐标。提供记录不等同于已认证物理循环。

## 固定预算与监督

PatchTST 使用原作者电池适配脚本，Adam 学习率 0.001，有效 batch 32、microbatch 16。iTransformer 使用原作者电池适配脚本，Adam 学习率 0.001，有效 batch 64、microbatch 32。CPMLP 使用原作者 Li-ion 固定选择表的架构、Adam 学习率 0.00005，有效 batch 32、microbatch 16。

TimeMixer++ 保留原作者多尺度混合主体，逐电池执行 FFT 与固定任务读出，Adam 学习率 0.001，有效 batch 512、microbatch 1。该预算是事先固定的 SOH 任务适配，公开来源未给出唯一电池任务官方预算。

四模型均 FP32、零 weight decay、constant 学习率、最多 100 epoch、least_epochs 5、patience 5。全有效 batch 的合法 query 与 anchor 分母分别固定，native-SOH 未来 query MSE 和 learned-anchor MSE 权重均为 1。四模型没有原生辅助损失或辅助前缀。

按 K100 source-validation native point-weighted MAPE 选模，update 0 不得入选。保留 INTENT 梯度日志、优化器、随机状态和 BatchNorm buffer 精确恢复。所有训练折使用同一预定配置，禁止目标域调参。

## 联合封存与评分

先核验原 84 个新训练与 16 个复用 source 选择封存，再封存新增 80 个 source 训练 receipt 哈希。联合状态必须达到 ALL_164_NEW_AND_16_REUSED_SOURCE_SELECTIONS_SEALED。在此状态前，扩展 test 数据入口拒绝访问。

评分先严格加载所选 checkpoint，再复现保存的 source-validation 预测，只有 source 回放一致后才加载本折 test。新增单元全部读取扩展私有 fits，不复用旧模型绑定。预测、逐电池误差与 checkpoint 保存在私有目录，公开工件只包含脱敏聚合。

## 统计与披露

沿用原协议的两个已拟合种子先做同电池风险平均，再做域内电池均值，最后十域等权。保留 native MAE、RMSE、电池等权和点加权 MAPE、逐域逐种子、原六窗口、近远端与 source 监督覆盖分项。原十域已有研发曝光，CALCE 和 UL_PUR 小样本风险保持披露。

原寿命标量或未来 VIQ 输出头已适配为 learned anchor 与 128 个 native-SOH query。该输出适配与 TimeMixer++ 固定任务预算必须在聚合结果中披露。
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
    c.verify_base_lock()
    spec = c.read(c.SPEC)
    if spec != specification():
        raise RuntimeError("EXTENSION_SPEC_DOES_NOT_MATCH_FIXED_REGISTRATION")
    acceptance, acceptance_relative = _relative_file(acceptance_path)
    certificate = c.read(acceptance)
    if certificate.get("passed") is not True and certificate.get("status") not in (
            "PASS", "PASSED", "ACCEPTED", "IMPLEMENTATION_ACCEPTANCE_PASSED"):
        raise RuntimeError("ENGINEERING_ACCEPTANCE_REQUIRED_BEFORE_EXECUTION_LOCK")
    ready_path = c.base.PUBLIC / "SOURCE_DATA_DELIVERY_VERIFIED.json"
    ready = c.read(ready_path)
    if ready["status"] != "SOURCE_DATA_DELIVERY_VERIFIED" or ready["source_packs"] != 20:
        raise RuntimeError("TWENTY_FROZEN_SOURCE_DATA_PACKS_REQUIRED")
    codes = {relative:c.sha(path) for path, relative in map(_relative_file, code_paths)}
    required_codes = {"scripts/viq10lodo_extension/" + name + ".py"
                      for name in ("common", "protocol", "model", "train_native", "io", "evaluate")}
    if not required_codes.issubset(codes):
        raise RuntimeError("EXTENSION_EXECUTION_CODE_IDENTITIES_REQUIRED")
    required_artifacts = [c.SPEC, c.TASK, acceptance, ready_path,
        c.base.REPORT / "EXPERIMENT_LOCK.json", c.base.PUBLIC / "SOURCE_QUERY_ANCHOR_SUPPORT.json",
        c.base.PRIVATE / "data" / "DATA_MANIFEST.json"]
    artifacts = {relative:c.sha(path) for path, relative in map(_relative_file,
        list(artifact_paths) + required_artifacts)}
    if extra is not None:
        serialized = json.dumps(extra, ensure_ascii=False)
        if ":\\" in serialized or ":/" in serialized:
            raise ValueError("PRIVATE_ABSOLUTE_PATH_IN_PUBLIC_LOCK_EXTRA")
    lock = dict(status="SOURCE_ONLY_EXECUTION_LOCKED", stage=c.STAGE, units=spec["units"],
        new_fits=80, reused_units=0, combined_main_units=180, combined_new_fits=164,
        combined_reused_units=16, base_lock_sha256=c.BASE_LOCK_SHA256,
        configurations=spec["configurations"], code_sha256=codes, artifact_sha256=artifacts,
        engineering_acceptance_path=acceptance_relative,
        source_selection_only_before_heldout_evaluation=True, target_gate=c.SOURCE_SEAL_STATUS,
        extra={} if extra is None else extra)
    path = c.REPORT / "EXPERIMENT_LOCK.json"
    if path.exists() and c.read(path) != lock:
        raise RuntimeError("EXECUTION_LOCK_ALREADY_EXISTS_WITH_DIFFERENT_IDENTITY")
    c.write(path, lock)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        print("FIXED_EXTENSION_PROTOCOL_READY", len(prepare_protocol()["units"]), "units", flush=True)
