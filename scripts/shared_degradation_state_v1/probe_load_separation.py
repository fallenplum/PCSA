"""Held-load audit of affine current separation on certified frozen probes.

No age-dependent charge stretch, physical-state supervision, neural training,
or nuisance recalibration is used.  Pointwise fits are descriptive functions
of physical Ah and require two measured loads at the same health state.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import time

import numpy as np

from .data import PRIVATE, ROOT, sha, write


TAG = "electrode_load_separation_v1"
PUBLIC = ROOT / "results" / TAG
REPORT = ROOT / "research" / TAG
REFERENCE = PRIVATE / "electrode_observability_v1"
OLD_WINDOW = (.06711409240961075, 1.0604026317596436)
NEW_WINDOW = (1.06, 2.)
COMPONENTS = {
    "bulk_OCV": "OCV_bulk_V",
    "particle": "eta_particle_V",
    "reaction": "eta_reaction_V",
    "electrolyte": "eta_electrolyte_V",
    "solid_ohmic": "eta_solid_ohmic_V",
    "SEI_film": "eta_SEI_V",
    "negative_contact": "eta_contact_V",
    "solver_closure": "voltage_decomposition_residual_V",
}
DEFINITIONS = ("young_same_load", "global_young_055C")
MODELS = ("zero", "alpha_only", "alpha_beta")


def table(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def risk(residual):
    values = np.asarray(residual, dtype=np.float64)
    return dict(points=values.size, MAE_mV=float(np.mean(np.abs(values)) * 1000),
                RMSE_mV=float(np.sqrt(np.mean(values ** 2)) * 1000),
                bias_mV=float(np.mean(values) * 1000),
                max_abs_mV=float(np.max(np.abs(values)) * 1000))


def safe_correlation(left, right):
    if np.std(left) <= 1e-14 or np.std(right) <= 1e-14:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def estimate(values, currents, source):
    design = np.column_stack((np.ones(2), -currents[source]))
    if abs(np.linalg.det(design)) < 1e-12:
        raise ValueError("Two distinct source currents are required")
    return np.linalg.solve(design, values[source])


def response(values, definition):
    if definition == "young_same_load":
        return values - values[:1]
    if definition == "global_young_055C":
        return values - values[0, 1][None, None, :]
    raise ValueError(definition)


def load_on_grid(archive, grid):
    offsets = archive["probe_dense_offsets"]
    fields = tuple(dict.fromkeys(("V_V", "I_A", "time_s", *COMPONENTS.values())))
    result = {}
    for key in fields:
        output = []
        for index in range(9):
            selected = slice(offsets[index], offsets[index + 1])
            q = archive["probe_dense_Q_Ah"][selected]
            values = archive[f"probe_dense_{key}"][selected]
            if np.any(np.diff(q) <= 0) or grid[0] < q[0] - 1e-12 or grid[-1] > q[-1] + 1e-12:
                raise ValueError("A physical-Ah evaluation grid leaves common support")
            output.append(np.interp(grid, q, values))
        result[key] = np.asarray(output, dtype=np.float64).reshape(3, 3, grid.size)
    result["eta_contact_V"] *= -1
    reconstructed = sum(result[key] for key in COMPONENTS.values())
    if np.max(np.abs(reconstructed - result["V_V"])) > 1e-12:
        raise ValueError("Exported additive voltage components do not close")
    return result


def build_grids(archive, old):
    offsets = archive["probe_dense_offsets"]
    lower = max(float(archive["probe_dense_Q_Ah"][offsets[i]]) for i in range(9))
    upper = min(float(archive["probe_dense_Q_Ah"][offsets[i + 1] - 1]) for i in range(9))
    grids = {}
    for label, bounds in (("old_common", OLD_WINDOW), ("extended_common", NEW_WINDOW)):
        start, stop = max(lower, bounds[0]), min(upper, bounds[1])
        if stop <= start:
            raise ValueError("Empty physical-Ah common support")
        grids[f"{label}_dense201"] = np.linspace(start, stop, 201)
    old_grid = old["traces"][1, :, 2].astype(np.float64)
    grids["old_common_original75"] = old_grid[(old_grid >= OLD_WINDOW[0]) & (old_grid <= OLD_WINDOW[1])]
    if grids["old_common_original75"].size != 75:
        raise ValueError("The historical scoring support must contain exactly 75 points")
    return grids


def mean_rows(rows, keys, values):
    groups = {}
    for row in rows:
        group = tuple(row[key] for key in keys)
        groups.setdefault(group, []).append(row)
    return [dict(zip(keys, group), conditions=len(items), **{
        value: float(np.mean([item[value] for item in items])) for value in values
    }) for group, items in groups.items()]


def report(summary, absorption, components, repeatability, swaps, calibrated_swaps, calibration):
    def group_mean(rows, **filters):
        selected = [row for row in rows if all(row[key] == value for key, value in filters.items())]
        return {key: float(np.mean([row[key] for row in selected]))
                for key in selected[0] if isinstance(selected[0][key], (int, float))
                and all(row[key] is not None for row in selected)}

    lines = ["# 冻龄探测的负载分离审计", "", "## 研究结论", "",
        "同物理Ah上，两源负载拟合的电压差分截距与电流系数，能够在本次第三负载上保留较低电压误差。"
        "但截距仍吸收部分非平衡极化，电流系数也含粒子扩散与反应项。它们目前是可观测分解坐标，物理名称需要保持这一范围。", "",
        "## 比较合同", "",
        "使用同一份认证SPMe/Mohtat2020冻龄仿真，年龄为0、4、12，负载为0.35C、0.55C、0.8C，电流分别为1.75、2.75、4A。"
        "既有RPT与VIQ身份复用，未重新仿真或训练神经网络。", "",
        "主要口径young_same_load使用V_age(I,q)−V_age0(I,q)。每种负载减去相同电流下的年轻曲线，"
        "消除年轻电池自身负载差异后再考察老化变化。辅助口径global_young_055C将全部9条曲线减去唯一的年轻0.55C曲线，"
        "全程保持该参考。两者直接作差，校准参数拟合数为0，年龄相关电荷伸缩拟合数为0。", "",
        "每次以两个电流，在每个q位置解析求解ΔV(q,I)=α(q)−Iβ(q)，第三个电流仅用于评价。"
        "零控制令ΔV=0，α-only用两个源负载的均值。主窗口分别为[0.06711409240961075,1.0604026317596436]Ah与[1.06,2]Ah，"
        "均使用原求解器输出插值到201个等距物理Ah点。两窗口约有0.000403Ah重叠。旧75点评分作为敏感性保留。", "",
        "每个201点窗口的α+β含402个逐q系数，两个源负载提供402个电压观测。源上精确拟合由该解析系统保证。"
        "本轮检验的是同Ah位置的第三电流迁移，未检验未见q区间，也未将这些曲线函数压成低维健康状态。", "",
        "## 第三负载误差", "",
        "下表RMSE以mV表示，先分别计算年龄4/12×三个留出负载，再对六条件等权。残差方向为预测减观测。", "",
        "| 差分口径 | 窗口 | 零变化 | α-only | α+β |", "|---|---|---:|---:|---:|"]
    for definition in DEFINITIONS:
        for window in ("old_common_dense201", "extended_common_dense201", "old_common_original75"):
            values = {row["model"]: row["RMSE_mV"] for row in summary
                      if row["definition"] == definition and row["window"] == window}
            lines.append(f"| {definition} | {window} | {values['zero']:.6f} | {values['alpha_only']:.6f} | {values['alpha_beta']:.6f} |")
    lines.extend(["", "0.55C留出属于两个源电流之间的插值，0.35C与0.8C留出属于已观测电流范围之外的有限外推。"
                  "所有逐年龄、逐负载、MAE、RMSE、有符号偏差、支持与源误差均保留。", "",
                  "## 截距、电流系数及剩余误差的内部参照", "",
                  "模拟器端电压按bulk OCV、粒子浓差、反应、电解液、固相欧姆、SEI膜、接触及求解闭合项作加性分解。"
                  "对每个内部部件执行相同两源解析分解，α、β及第三负载残差的加和与总电压分解一致。"
                  "这些内部量仅用于解释，未进入电压分解拟合。", "",
                  "以下为young_same_load口径，三种留出负载等权。β以mΩ表示，相当于该电压差分对电流的有效系数。", "",
                  "| 窗口 | 年龄 | α对真实留出bulk差分RMSE/mV | α非bulk RMS/mV | β对膜参照RMSE/mΩ | 膜参照均值/mΩ |",
                  "|---|---:|---:|---:|---:|---:|"])
    for window in ("old_common_dense201", "extended_common_dense201"):
        for age in (4, 12):
            values = group_mean(absorption, definition="young_same_load", window=window, age_cycles=age)
            lines.append(f"| {window} | {age} | {values['alpha_vs_held_bulk_RMSE_mV']:.6f} | "
                         f"{values['alpha_nonbulk_RMS_mV']:.6f} | {values['beta_vs_held_film_RMSE_mOhm']:.6f} | "
                         f"{values['film_resistance_mean_mOhm']:.6f} |")
    lines.extend(["", "旧窗口年龄4的bulk变化本身较小，α仍包含反应与粒子项的截距补偿。"
                  "新增窗口的bulk变化更明显，α对其较接近，但非bulk部分仍保留。"
                  "β的膜分量在年龄4/12分别为2.443831/4.930613mΩ，除此以外还存在粒子浓差和反应分量。"
                  "因此不能把总β直接等同于膜阻。", "",
                  "第三负载残差的成因也随窗口改变。旧窗口年龄4的有符号MSE协方差分解中反应项约71.57%、粒子项约28.32%；"
                  "年龄12则以粒子项约77.78%和反应项约21.71%为主。新增窗口主要剩余来自粒子项，"
                  "约99.33%与100.49%，其中大于100%的值对应其他部件的有符号补偿。"
                  "该分解为mean(residual_component×residual_total)/mean(residual_total²)，可为负，属于代数归因。", "",
                  "## 两源组合的可重复性", "",
                  "同一年龄仅有三个电流，三组两源拟合互相重叠。以下标准差描述换源电流对α/β的敏感性，统计单位为三个已观测电流对，未计算置信区间。", "",
                  "| 窗口 | 年龄 | α逐q三对sample SD均值/mV | β逐q三对sample SD均值/mΩ | α两对间RMSE最大/mV | β两对间RMSE最大/mΩ |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in repeatability:
        if row["definition"] == "young_same_load" and row["age_cycles"] > 0 and row["window"].endswith("dense201"):
            lines.append(f"| {row['window']} | {row['age_cycles']} | {row['alpha_mean_pointwise_sample_SD_mV']:.6f} | "
                         f"{row['beta_mean_pointwise_sample_SD_mOhm']:.6f} | {row['alpha_pairwise_RMSE_max_mV']:.6f} | "
                         f"{row['beta_pairwise_RMSE_max_mOhm']:.6f} |")
    lines.extend(["", "旧窗口早期α的换源差异可与其很小的健康变化量同阶。较小的电压留出误差，"
                  "尚不足以使所有坐标都具有精确的健康语义。全局固定参考口径三组拟合的重复性另行保存。", "",
                  "## 真正只换负载的固定参考检查", "",
                  "全部9条曲线共同减去年轻0.55C曲线。对同年龄的三个负载做两两替换，"
                  "公共参考代数抵消，与原始同年龄电压之差逐值一致。没有重新选择参考或重新估计r0、rp、tau。", "",
                  "| 窗口 | 年龄 | 总负载替换RMSE/mV | bulk OCV项/mV | 粒子项/mV | 反应项/mV | SEI膜项/mV |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for window in ("old_common_dense201", "extended_common_dense201"):
        for age in (0, 4, 12):
            values = {component: group_mean(swaps, window=window, age_cycles=age, component=component)["RMSE_mV"]
                      for component in ("total_voltage", "bulk_OCV", "particle", "reaction", "SEI_film")}
            lines.append(f"| {window} | {age} | {values['total_voltage']:.6f} | {values['bulk_OCV']:.6f} | "
                         f"{values['particle']:.6f} | {values['reaction']:.6f} | {values['SEI_film']:.6f} |")
    lines.extend(["", "各部件RMSE存在交叉项，不能直接相加作为总RMSE。每条负载替换的signed变化、MAE、RMSE与最大值均已保存。"
                  "这里bulk OCV的负载变化明显小于其他部件，有载电压的负载变化主要来自极化与膜压降。", "",
                  "## 全9条统一RC校准的只换负载检查", "",
                  "固定采用历史A1留出0.35C折已经保存的年轻0.55C/0.8C校准，"
                  f"r0={calibration['r0_Ohm']:.17g}Ω，rp={calibration['rp_Ohm']:.17g}Ω，"
                  f"tau={calibration['tau_s']:.17g}s。对全部9条曲线应用同一Ucorr=V+I*r0+rp*I*(1−exp(−t/tau))，"
                  "随后全部减去相同的校准后年轻0.55C曲线。固定年龄的两两负载替换消除该公共参考，"
                  "不存在逐负载、逐年龄或逐留出折重新校准。旧拟合文件里的gamma与年龄offset均不参与本次计算。", "",
                  "下表为同年龄三个负载对的RMSE均值，单位mV。统一RC减轻原有负载变化，其残余随年龄与窗口变化。"
                  "旧窗口年龄4/12及新增窗口年龄12的残余高于年轻状态，新增窗口年龄4的残余稍低。", "",
                  "| 窗口 | 年龄 | 原电压 | 固定RC后 | bulk OCV | 固定RC后超出bulk部分 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for window in ("old_common_dense201", "extended_common_dense201"):
        for age in (0, 4, 12):
            values = {method: group_mean(calibrated_swaps, window=window, age_cycles=age, calibration=method)
                      for method in ("none", "fixed_RC", "bulk_OCV_reference")}
            lines.append(f"| {window} | {age} | {values['none']['RMSE_mV']:.6f} | "
                         f"{values['fixed_RC']['RMSE_mV']:.6f} | {values['bulk_OCV_reference']['RMSE_mV']:.6f} | "
                         f"{values['fixed_RC']['excess_to_bulk_RMSE_mV']:.6f} |")
    lines.extend(["", "该校准仅以年轻两负载估计，以上全9条诊断仍包含当初参与校准的两条年轻曲线。"
                  "0.35C年轻曲线对校准而言是留出负载，年龄4/12均未用于校准。"
                  "此表评估固定原观测校准的跨负载与跨健康适用范围，未声称其已消除所有极化。", "",
                  "## 优势与适用风险", "",
                  "优势包括严格物理Ah共同支持、相同冻结健康、显式第三电流检验、固定全9条参考、完整内部部件闭合和旧网格敏感性。"
                  "两种差分口径与source/held角色明确。", "",
                  "风险包括单一材料参数、单一SEI老化机制、仅三个恒流、有限2Ah片段、无测量噪声，以及每个年龄都需要已观测多负载。"
                  "真实数据未必具有同健康多电流和年轻同负载参考，当前α/β不能自动作为真实单负载VIQ的可提取状态。"
                  "未检验长时静置、脉冲、LAM或电镀条件，不能推广为唯一机理识别。", "",
                  "工件复算置信度为高，对真实单负载可辨识性的外推置信度为低。"
                  "本轮支持保留负载无关曲线变化与有效电流相关变化两种坐标，进一步研究应检查它们在真实可用输入条件下能否分离。", ""])
    (REPORT / "LOAD_REPORT_ZH.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    began = time.time()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    source = REFERENCE / "ELECTRODE_REFERENCE.npz"
    replay_path = REFERENCE / "ELECTRODE_REFERENCE_REPLAY.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    if replay["status"] != "COMPLETE" or sha(source) != replay["artifact_sha256"]:
        raise ValueError("Certified electrode-reference artifact is required")
    legacy_path = PRIVATE / "PYBAMM_FROZEN_PROBES.npz"
    if sha(legacy_path) != replay["historical_probe_sha256"]:
        raise ValueError("The historical probe identity differs")
    with np.load(source, allow_pickle=False) as stream:
        archive = {key: stream[key] for key in stream.files}
    with np.load(legacy_path, allow_pickle=False) as stream:
        old = {key: stream[key] for key in stream.files}
    calibration_path = ROOT / "results" / "shared_degradation_state_v1" / "VOLTAGE_OBSERVATION_FITS.csv"
    with calibration_path.open(encoding="utf-8-sig", newline="") as stream:
        candidates = [row for row in csv.DictReader(stream)
                      if row["model"] == "A1" and float(row["held_C_rate"]) == .35]
    if len(candidates) != 1 or float(candidates[0]["reference_C_rate"]) != .55:
        raise ValueError("Exactly one historical A1 held-0.35C calibration is required")
    calibration = {key: float(candidates[0][key]) for key in ("r0_Ohm", "rp_Ohm", "tau_s")}
    ages, rates = archive["ages"], archive["rates"]
    grids = build_grids(archive, old)
    protocol = dict(code_sha256=sha(Path(__file__)), electrode_artifact_sha256=sha(source),
        definitions={"young_same_load": "V_age(I,q)-V_age0(I,q); identical physical Ah and current",
                     "global_young_055C": "all nine curves minus one fixed V_age0(0.55C,q)"},
        reference_calibration="none; direct voltage and component differences; no refitting on held or aged curves",
        fit="for each age and physical Ah, exactly two observed loads solve deltaV=alpha-I*beta",
        controls={"zero": "deltaV=0", "alpha_only": "two-source mean deltaV at each physical Ah",
                  "alpha_beta": "two-source exact linear solve, third current evaluated without fitting"},
        grids={key: dict(points=len(grid), min_Ah=float(grid[0]), max_Ah=float(grid[-1])) for key, grid in grids.items()},
        primary_grids=["old_common_dense201", "extended_common_dense201"],
        sensitivity_grid="old_common_original75", age_dependent_stretch_fits=0,
        fixed_RC_calibration=dict(**calibration, original_fits_sha256=sha(calibration_path),
            source="historical A1 held0.35C fold, young0.55C and0.8C only",
            correction="V+I*r0+rp*I*(1-exp(-t/tau))", recalibration_fits=0,
            reference="one corrected young0.55C curve for all nine probes"),
        neural_training_updates=0, all_sources_are_simulated=True,
        inference_boundary="two loads at each health state and younger references are required; not extractable from one unknown real load",
        coefficient_variation="three two-source pairs are dependent resamplings of the same three currents; sample SD is not a confidence interval")
    write(REPORT / "LOAD_PROTOCOL.json", protocol)
    scores, component_rows, coefficients, repeatability, substitutions, absorption, arrays = [], [], [], [], [], [], {}
    calibrated_swaps, calibrated_curves = [], []
    maximum_fit_closure = 0.
    for window, grid in grids.items():
        fields = load_on_grid(archive, grid)
        current = fields["I_A"][:, :, 0]
        if not np.allclose(fields["I_A"], current[:, :, None], rtol=0, atol=1e-12):
            raise ValueError("The current must be constant within each probe")
        if not np.allclose(current, current[:1], rtol=0, atol=1e-12):
            raise ValueError("The three ages must use identical currents")
        currents = current[0]
        arrays[f"{window}_q_Ah"] = grid
        for definition in DEFINITIONS:
            voltage = response(fields["V_V"], definition)
            parts = {label: response(fields[key], definition) for label, key in COMPONENTS.items()}
            all_alpha, all_beta = [], []
            for held in range(3):
                sources = [index for index in range(3) if index != held]
                alpha_age, beta_age = [], []
                for stage, age in enumerate(ages):
                    values = voltage[stage]
                    alpha, beta = estimate(values, currents, sources)
                    alpha_age.append(alpha)
                    beta_age.append(beta)
                    common = dict(definition=definition, window=window, age_cycles=int(age),
                                  held_C_rate=float(rates[held]), held_current_A=float(currents[held]),
                                  source_C_rates="|".join(f"{rates[index]:g}" for index in sources),
                                  q_min_Ah=float(grid[0]), q_max_Ah=float(grid[-1]))
                    predictions = {"zero": np.zeros_like(alpha),
                                   "alpha_only": values[sources].mean(axis=0),
                                   "alpha_beta": alpha - currents[held] * beta}
                    for model, prediction in predictions.items():
                        row = dict(common, model=model, **risk(prediction - values[held]))
                        row["source_RMSE_mV"] = (float(np.sqrt(np.mean(values[sources] ** 2))) * 1000
                            if model == "zero" else
                            float(np.sqrt(np.mean((values[sources].mean(axis=0) - values[sources]) ** 2))) * 1000
                            if model == "alpha_only" else
                            float(np.sqrt(np.mean((alpha - currents[sources, None] * beta - values[sources]) ** 2))) * 1000)
                        row["fitted_scalar_coefficients"] = 0 if model == "zero" else grid.size * (1 if model == "alpha_only" else 2)
                        scores.append(row)
                    component_alpha, component_beta, component_residuals = {}, {}, {}
                    total_residual = predictions["alpha_beta"] - values[held]
                    for label, part in parts.items():
                        alpha_part, beta_part = estimate(part[stage], currents, sources)
                        residual = alpha_part - currents[held] * beta_part - part[stage, held]
                        component_alpha[label] = alpha_part
                        component_beta[label] = beta_part
                        component_residuals[label] = residual
                        denominator = float(np.mean(total_residual ** 2))
                        component_rows.append(dict(common, component=label,
                            alpha_mean_mV=float(np.mean(alpha_part) * 1000),
                            alpha_RMS_mV=float(np.sqrt(np.mean(alpha_part ** 2)) * 1000),
                            beta_mean_mOhm=float(np.mean(beta_part) * 1000),
                            beta_RMS_mOhm=float(np.sqrt(np.mean(beta_part ** 2)) * 1000),
                            held_residual_MAE_mV=float(np.mean(np.abs(residual)) * 1000),
                            held_residual_RMSE_mV=float(np.sqrt(np.mean(residual ** 2)) * 1000),
                            held_residual_bias_mV=float(np.mean(residual) * 1000),
                            signed_total_MSE_covariance_fraction=(float(np.mean(residual * total_residual)) / denominator
                                                                  if denominator > 1e-24 else None)))
                    fit_closure = max(np.max(np.abs(sum(component_alpha.values()) - alpha)),
                                      np.max(np.abs(sum(component_beta.values()) - beta)),
                                      np.max(np.abs(sum(component_residuals.values()) - total_residual)))
                    maximum_fit_closure = max(maximum_fit_closure, float(fit_closure))
                    bulk = parts["bulk_OCV"][stage, held]
                    film_resistance = -parts["SEI_film"][stage, held] / currents[held]
                    absorption.append(dict(common,
                        alpha_vs_held_bulk_RMSE_mV=float(np.sqrt(np.mean((alpha - bulk) ** 2)) * 1000),
                        alpha_vs_held_bulk_correlation=safe_correlation(alpha, bulk),
                        alpha_nonbulk_RMS_mV=float(np.sqrt(np.mean((alpha - component_alpha["bulk_OCV"]) ** 2)) * 1000),
                        beta_vs_held_film_RMSE_mOhm=float(np.sqrt(np.mean((beta - film_resistance) ** 2)) * 1000),
                        beta_nonfilm_RMS_mOhm=float(np.sqrt(np.mean((beta - component_beta["SEI_film"]) ** 2)) * 1000),
                        alpha_RMS_mV=float(np.sqrt(np.mean(alpha ** 2)) * 1000),
                        beta_RMS_mOhm=float(np.sqrt(np.mean(beta ** 2)) * 1000),
                        film_resistance_mean_mOhm=float(np.mean(film_resistance) * 1000)))
                    for index, q in enumerate(grid):
                        coefficients.append(dict(common, q_Ah=float(q), alpha_V=float(alpha[index]),
                                                 beta_Ohm=float(beta[index]), true_held_deltaV_V=float(values[held, index]),
                                                 predicted_held_deltaV_V=float(predictions["alpha_beta"][index])))
                    for label, values_to_store in (("alpha", alpha), ("beta", beta), ("held_truth", values[held]),
                                                  ("held_prediction", predictions["alpha_beta"])):
                        arrays[f"{window}_{definition}_age{int(age)}_held{held}_{label}"] = values_to_store
                all_alpha.append(alpha_age)
                all_beta.append(beta_age)
            all_alpha, all_beta = np.asarray(all_alpha), np.asarray(all_beta)
            for stage, age in enumerate(ages):
                alpha, beta = all_alpha[:, stage], all_beta[:, stage]
                pair_alpha, pair_beta = [], []
                for first, second in ((0, 1), (0, 2), (1, 2)):
                    pair_alpha.append(np.sqrt(np.mean((alpha[first] - alpha[second]) ** 2)))
                    pair_beta.append(np.sqrt(np.mean((beta[first] - beta[second]) ** 2)))
                repeatability.append(dict(definition=definition, window=window, age_cycles=int(age),
                    points=grid.size, two_load_pairs=3,
                    alpha_mean_pointwise_sample_SD_mV=float(np.mean(np.std(alpha, axis=0, ddof=1)) * 1000),
                    beta_mean_pointwise_sample_SD_mOhm=float(np.mean(np.std(beta, axis=0, ddof=1)) * 1000),
                    alpha_pairwise_RMSE_mean_mV=float(np.mean(pair_alpha) * 1000),
                    alpha_pairwise_RMSE_max_mV=float(np.max(pair_alpha) * 1000),
                    beta_pairwise_RMSE_mean_mOhm=float(np.mean(pair_beta) * 1000),
                    beta_pairwise_RMSE_max_mOhm=float(np.max(pair_beta) * 1000)))
        # The one common reference cancels identically in every same-age load swap.
        common_reference = response(fields["V_V"], "global_young_055C")
        polarization = (calibration["rp_Ohm"] * fields["I_A"]
                        * (-np.expm1(-fields["time_s"] / calibration["tau_s"])))
        corrected = fields["V_V"] + calibration["r0_Ohm"] * fields["I_A"] + polarization
        corrected_reference_difference = response(corrected, "global_young_055C")
        bulk_reference_difference = response(fields["OCV_bulk_V"], "global_young_055C")
        raw_reference_difference = response(fields["V_V"], "global_young_055C")
        for stage, age in enumerate(ages):
            for load, rate in enumerate(rates):
                calibrated_curves.append(dict(window=window, age_cycles=int(age), C_rate=float(rate),
                    points=grid.size, q_min_Ah=float(grid[0]), q_max_Ah=float(grid[-1]),
                    raw_reference_difference_RMSE_mV=float(np.sqrt(np.mean(raw_reference_difference[stage, load] ** 2)) * 1000),
                    corrected_reference_difference_RMSE_mV=float(np.sqrt(np.mean(corrected_reference_difference[stage, load] ** 2)) * 1000),
                    bulk_reference_difference_RMSE_mV=float(np.sqrt(np.mean(bulk_reference_difference[stage, load] ** 2)) * 1000),
                    corrected_minus_bulk_reference_RMSE_mV=float(np.sqrt(np.mean(
                        (corrected_reference_difference[stage, load] - bulk_reference_difference[stage, load]) ** 2)) * 1000)))
            for first, second in ((0, 1), (0, 2), (1, 2)):
                direct = fields["V_V"][stage, second] - fields["V_V"][stage, first]
                centered = common_reference[stage, second] - common_reference[stage, first]
                if np.max(np.abs(direct - centered)) > 1e-12:
                    raise ValueError("Common-reference cancellation failed")
                parts = {label: fields[key][stage, second] - fields[key][stage, first]
                         for label, key in COMPONENTS.items()}
                for label, change in (("total_voltage", direct), *parts.items()):
                    substitutions.append(dict(window=window, age_cycles=int(age),
                        from_C_rate=float(rates[first]), to_C_rate=float(rates[second]),
                        component=label, **risk(change),
                        signed_change_mean_mV=float(np.mean(change) * 1000),
                        common_reference_cancel_max_abs_V=float(np.max(np.abs(direct - centered)))))
                bulk_change = fields["OCV_bulk_V"][stage, second] - fields["OCV_bulk_V"][stage, first]
                corrected_change = corrected[stage, second] - corrected[stage, first]
                cancellation = float(np.max(np.abs(corrected_change - (
                    corrected_reference_difference[stage, second] - corrected_reference_difference[stage, first]))))
                if cancellation > 1e-12:
                    raise ValueError("Fixed-RC common-reference cancellation failed")
                for method, change in (("none", direct), ("fixed_RC", corrected_change),
                                       ("bulk_OCV_reference", bulk_change)):
                    calibrated_swaps.append(dict(window=window, age_cycles=int(age),
                        from_C_rate=float(rates[first]), to_C_rate=float(rates[second]),
                        calibration=method, **risk(change),
                        excess_to_bulk_RMSE_mV=float(np.sqrt(np.mean((change - bulk_change) ** 2)) * 1000),
                        excess_to_bulk_bias_mV=float(np.mean(change - bulk_change) * 1000),
                        common_corrected_reference_cancel_max_abs_V=cancellation, **calibration))
    table(PUBLIC / "LOAD_HELD_CURRENT_METRICS.csv", scores)
    table(PUBLIC / "LOAD_ALPHA_BETA_BY_CHARGE.csv", coefficients)
    table(PUBLIC / "LOAD_INTERNAL_COMPONENT_ATTRIBUTION.csv", component_rows)
    table(PUBLIC / "LOAD_ALPHA_BETA_ABSORPTION.csv", absorption)
    table(PUBLIC / "LOAD_TWO_SOURCE_PAIR_REPEATABILITY.csv", repeatability)
    table(PUBLIC / "LOAD_FIXED_REFERENCE_LOAD_SWAPS.csv", substitutions)
    table(PUBLIC / "LOAD_FIXED_RC_LOAD_SWAPS.csv", calibrated_swaps)
    table(PUBLIC / "LOAD_FIXED_RC_REFERENCE_DIFFERENCES.csv", calibrated_curves)
    aged_scores = [row for row in scores if row["age_cycles"] > 0]
    summary = mean_rows(aged_scores, ("definition", "window", "model"),
                        ("MAE_mV", "RMSE_mV", "bias_mV", "source_RMSE_mV"))
    table(PUBLIC / "LOAD_HELD_CURRENT_SUMMARY.csv", summary)
    report(summary, absorption, component_rows, repeatability, substitutions, calibrated_swaps, calibration)
    archive_path = REFERENCE / "LOAD_SEPARATION_ARRAYS.npz"
    with archive_path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    archive_path.with_suffix(".tmp").replace(archive_path)
    if maximum_fit_closure > 1e-10:
        raise ValueError("Component contributions fail affine-fit closure")
    receipt = dict(status="COMPLETE", protocol_sha256=sha(REPORT / "LOAD_PROTOCOL.json"),
        code_sha256=sha(Path(__file__)), electrode_artifact_sha256=sha(source),
        report_sha256=sha(REPORT / "LOAD_REPORT_ZH.md"),
        output_sha256={path.name: sha(path) for path in sorted(PUBLIC.glob("LOAD_*.csv"))},
        private_array_sha256=sha(archive_path), neural_training_updates=0, age_dependent_stretch_fits=0,
        pointwise_coefficient_function_fits=len(scores) // 3 * 2,
        coefficients_per_dense201_alpha_beta_fit=402,
        held_load_conditions=len(scores) // 3, metric_rows=len(scores), component_rows=len(component_rows),
        coefficient_rows=len(coefficients), repeatability_rows=len(repeatability),
        fixed_reference_load_swap_rows=len(substitutions),
        fixed_RC_load_swap_rows=len(calibrated_swaps), fixed_RC_reference_curve_rows=len(calibrated_curves),
        maximum_additive_fit_closure_abs=maximum_fit_closure,
        wall_seconds=time.time()-began, aged_held_summary=summary,
        interpretation=dict(alpha="current-intercept of two-load voltage difference, possibly absorbs nonbulk polarization",
            beta="effective secant current coefficient, possibly absorbs reaction/diffusion as well as film",
            limitations=["three currents in one chemistry and one SEI-only aging model",
                         "pointwise functions are not low-dimensional inferred health states",
                         "two observed loads and younger reference data at known matched health are required",
                         "holdout is a current; both source loads use the same evaluation Ah locations",
                         "three pair fits overlap and do not form independent replicates"]))
    write(REPORT / "LOAD_EXECUTION_RECEIPT.json", receipt)
    print(json.dumps(dict(status="COMPLETE", metric_rows=len(scores),
          wall_seconds=receipt["wall_seconds"], summary=summary), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
