"""N33 pre-training structural and representation audit."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
import _bootstrap  # noqa: F401
import run_n7_pretraining_audit as n7
import run_n32_local_cycle_attribution as n32
from src.models.n33_input_representation import N33InputRepresentationModel, N33PatchEncoder

LOCK_PATH = ROOT / "configs" / "N33_INPUT_REPRESENTATION_LOCK.json"
LOCK = json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(2024)
    curves = torch.randn(2, 100, 4, 300)
    curves[:, :, 3] = torch.linspace(0.0, 1.0, 300)
    physical = torch.randn(2, 100, 3)
    mask = torch.ones(2, 100, dtype=torch.bool)
    anchor = torch.randn(2)
    return curves, physical, mask, anchor


def main() -> int:
    device = torch.device("cpu")
    curves, physical, mask, anchor = make_inputs()
    base = n7.build_base(device).eval()
    models = {cell: N33InputRepresentationModel(cell, copy.deepcopy(base)).eval() for cell in LOCK["cells"]}
    reference = models["B0_SADT"](curves, physical, mask, anchor)[0]
    initial_diffs = {}
    core_hashes = {}
    for cell, model in models.items():
        output, _ = model(curves, physical, mask, anchor)
        initial_diffs[cell] = float((output - reference).abs().max())
        core_hashes[cell] = n32.core_hash(model.base)
    candidate_counts = {cell: int(sum(p.numel() for p in model.parameters())) for cell, model in models.items() if cell != "B0_SADT"}
    candidate_active = {cell: int(sum(p.numel() for p in model.parameters() if p.requires_grad)) for cell, model in models.items() if cell != "B0_SADT"}

    pos = N33PatchEncoder("pos").eval()
    none = N33PatchEncoder("none").eval()
    none.load_state_dict(pos.state_dict())
    local = curves[:, :, :3, :].clone()
    reshaped = local.reshape(2, 100, 3, 15, 20).permute(0, 1, 3, 2, 4)
    permuted = reshaped[:, :, torch.arange(14, -1, -1)].permute(0, 1, 3, 2, 4).reshape(2, 100, 3, 300)
    pos_change = float((pos.hidden_representation(local) - pos.hidden_representation(permuted)).abs().max())
    none_change = float((none.hidden_representation(local) - none.hidden_representation(permuted)).abs().max())

    delta_model = models["C3_DELTA_POS"]
    delta_a = delta_model._delta_input(curves, mask)
    shifted = curves.clone(); shifted[:, :, :3] += 0.37
    delta_shift_error = float((delta_a - delta_model._delta_input(shifted, mask)).abs().max())

    grad_model = N33InputRepresentationModel("C1_ABS_POS", copy.deepcopy(base)).train()
    grad_output, _ = grad_model(curves, physical, mask, anchor)
    grad_output.sum().backward()
    grad_norm = float(grad_model.local_encoder.output_projection.weight.grad.float().norm())
    split_reference = ROOT / "audit" / "N32_DATA_SPLIT_AND_LEAKAGE_AUDIT.json"
    split_status = json.loads(split_reference.read_text(encoding="utf-8")).get("status") if split_reference.is_file() else "MISSING"
    audit = {
        "status": "PASS" if max(initial_diffs.values()) <= 1e-7 and len(set(candidate_counts.values())) == 1 and len(set(candidate_active.values())) == 1 and none_change <= 1e-6 and pos_change > 1e-8 and delta_shift_error <= 1e-6 and grad_norm > 1e-12 and split_status == "PASS" else "FAIL",
        "protocol": LOCK["protocol"],
        "lock_sha256": sha_file(LOCK_PATH),
        "initial_equivalence_max_abs": initial_diffs,
        "shared_core_hashes": core_hashes,
        "candidate_parameter_counts": candidate_counts,
        "candidate_active_parameter_counts": candidate_active,
        "candidate_parameter_spread": max(candidate_counts.values()) - min(candidate_counts.values()),
        "candidate_active_parameter_spread": max(candidate_active.values()) - min(candidate_active.values()),
        "position_permutation_max_change": pos_change,
        "no_position_permutation_max_change": none_change,
        "delta_public_shift_max_abs": delta_shift_error,
        "zero_projection_gradient_norm": grad_norm,
        "inherited_n32_split_audit_status": split_status,
        "outer_target_accessed": False,
        "future_target_used": False,
    }
    out = ROOT / "audit" / "N33_P0_5_STRUCTURAL_AUDIT.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = ROOT / "audit" / "N33_INPUT_REPRESENTATION_AUDIT.md"
    report.write_text(
        "# N33 输入表示训前审计\n\n"
        f"状态：**{audit['status']}**。\n\n"
        f"六个 cell 的初始输出与 B0 最大差异：`{max(initial_diffs.values()):.3e}`。候选支路参数计数：`{candidate_counts}`；active 参数计数：`{candidate_active}`。\n\n"
        f"保留 patch 位置时，反转 patch 顺序的最大输出变化为 `{pos_change:.6g}`；无位置控制为 `{none_change:.6g}`。这验证了控制组不保留 patch identity。\n\n"
        f"公共平移下 delta 最大差异为 `{delta_shift_error:.3e}`；zero-start 输出投影首阶梯度范数为 `{grad_norm:.6g}`。继承的 N32 数据隔离审计状态：`{split_status}`。\n\n"
        "该审计只证明实现、参数匹配和信息边界，不证明任何输入表示具有未来预测增益。\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
