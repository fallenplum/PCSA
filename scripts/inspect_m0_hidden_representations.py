"""Selected-state inference only; hidden/residual representations are not physical states."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.utils.data import DataLoader
from m0_common import OUT, LOCK, FOLDS, SourceDataset, batch_device, load_fold, read_json, verify_complete, write_csv, write_json
from src.models.m0_anchored_mamba2 import M0Model
from run_m0_anchored_mamba2 import environment


def rms(t): return t.float().square().mean(dim=(1, 2)).sqrt().cpu().tolist()


def main():
    torch.set_num_threads(4); config = read_json(LOCK); records = []
    for fold in FOLDS:
        data, train, val, stats, lineage = load_fold(fold)
        loader = DataLoader(SourceDataset(data, val, stats), batch_size=32, shuffle=False, num_workers=0)
        for marker in sorted(OUT.glob(f"R*/{fold}/seed*/COMPLETE.json")):
            run = marker.parent; manifest, metrics = verify_complete(run)
            model = M0Model(manifest["variant"], config["capacity"]).cuda().eval()
            model.load_state_dict(torch.load(run / "selected_model.pt", map_location="cpu", weights_only=True))
            captured = {}; hooks = []
            blocks = model.core.history_blocks if model.mamba is None else model.mamba.blocks
            for i, block in enumerate(blocks):
                def capture(module, args, kwargs, result, index=i):
                    if model.mamba is None:
                        captured[index] = {"block_output_rms": rms(result[0]), "branch_or_update_rms": rms(result[0] - args[0]),
                            "residual_carry_rms": [None] * len(args[0])}
                    else:
                        captured[index] = {"block_output_rms": rms(result[0] + result[1]), "branch_or_update_rms": rms(result[0]),
                            "residual_carry_rms": rms(result[1])}
                hooks.append(block.register_forward_hook(capture, with_kwargs=True))
            with torch.no_grad():
                for raw in loader:
                    b = batch_device(raw, "cuda")
                    output = model(b["curves"], b["physical"], b["cycle_mask"], b["soh_prefix"])
                    history = output.history.float(); pooled = history.mean(1)
                    hidden = rms(history); adjacent = rms(history[:, 1:] - history[:, :-1])
                    pooled_l2 = pooled.norm(dim=1).cpu().tolist()
                    for j, battery in enumerate(b["battery_id"]):
                        record = {"variant": manifest["variant"], "fold": fold, "seed": manifest["seed"],
                            "battery_id": battery, "source_domain": b["dataset"][j], "history_shape": "100x128",
                            "pooled_shape": "128", "history_rms": hidden[j], "pooled_l2_norm": pooled_l2[j],
                            "adjacent_token_difference_rms": adjacent[j], "scope": "development_source_validation"}
                        for index, scalars in captured.items():
                            for name, vals in scalars.items(): record[f"layer{index}_{name}"] = vals[j]
                        records.append(record)
            for hook in hooks: hook.remove()
            del model
            torch.cuda.empty_cache()
            print(f"hidden diagnostics {run.relative_to(OUT)}", flush=True)
        del data
    write_csv(OUT / "M0_HIDDEN_REPRESENTATION_DIAGNOSTICS.csv", records)
    write_json(ROOT / "audit/M0_HIDDEN_REPRESENTATION_AUDIT.json", {"status": "DESCRIPTIVE_ONLY", "environment": environment(),
        "source_validation_battery_appearances": len(records), "training_or_tuning": False,
        "definitions": {"history_rms": "post final norm, over 100 valid tokens and 128 features",
            "pooled_l2_norm": "masked-mean representation; all canonical tokens valid",
            "adjacent_token_difference_rms": "representation difference, not recurrent-state identification",
            "mamba_block_output_rms": "pre terminal norm branch + carried residual",
            "mamba_branch_or_update_rms": "official Block mixer branch output",
            "transformer_branch_or_update_rms": "whole attention+MLP block output minus block input",
            "residual_carry_rms": "official Mamba Block residual; no counterpart measured for Transformer"},
        "interpretation": "different branch definitions; no direct cross-backbone branch-norm causal comparison; no claim of SEI/LLI/LAM/knee",
        "padding_invariance": "synthetic CUDA P0 test; real canonical inputs have no invalid history tokens",
        "mechanism_specific_failure_mode": "NOT_ESTABLISHED"})


if __name__ == "__main__": main()
