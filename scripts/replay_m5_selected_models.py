"""Independent FP32 weight replay and observational normalization/gate traces."""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_m5_local_gating import evaluate
from m5_common import *
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from src.models.m5_local_gating import M5Model


def main():
    cfg = read_json(LOCK)
    torch.set_num_threads(4)
    checks, traces, compensators = [], [], []
    started = time.perf_counter()
    for fold in FOLDS:
        data, train, val, stats, lineage = load_fold(fold)
        assert lineage == read_json(ROOT / "audit/M5_PREFLIGHT.json")["lineage"][fold]
        loader = DataLoader(SourceDataset(data, val, stats), batch_size=32, shuffle=False, num_workers=0)
        for seed in cfg["seeds"]:
            for variant in cfg["variants"]:
                path = run_path(variant, fold, seed)
                manifest, expected, rows = verify(path)
                set_seed(seed)
                model = M5Model(variant).cuda().eval()
                assert module_hash(model) == manifest["initial_full_state_sha256"]
                model.load_state_dict(torch.load(path / "selected_model.pt", map_location="cpu", weights_only=True))
                actual_rows, actual = evaluate(model, loader)
                for k,v in actual.items():
                    if isinstance(v,float):
                        assert abs(v-expected[k]) < 1e-8, (variant,fold,seed,k)
                original = {r["battery_id"]: r for r in rows}
                for row in actual_rows:
                    assert abs(row["mape_percent"]-float(original[row["battery_id"]]["mape_percent"])) < 1e-8
                checks.append({"variant":variant,"fold":fold,"seed":seed,"status":"PASS","batteries":len(actual_rows),"macro_mape_percent":actual["dataset_macro_mape_percent"]})
                active = {}
                def norm_hook(layer):
                    def capture(norm,args):
                        y,z = args
                        y = y.detach().float()
                        s = torch.ones_like(y) if z is None else F.silu(z.detach().float())
                        gated = y*s
                        plain = y*torch.rsqrt(y.square().mean(-1,keepdim=True)+norm.eps)*norm.weight.float()
                        transformed = gated*torch.rsqrt(gated.square().mean(-1,keepdim=True)+norm.eps)*norm.weight.float()
                        cosine = F.cosine_similarity(plain,transformed,dim=-1)
                        for i,battery in enumerate(active["battery_id"]):
                            traces.append({"variant":variant,"fold":fold,"seed":seed,"layer":layer,"battery_id":battery,"dataset":active["dataset"][i],
                                "z_gate_enabled":z is not None,"silu_z_mean":float(s[i].mean()),"silu_z_negative_fraction":float((s[i]<0).float().mean()),
                                "silu_z_channel_std_mean_over_cycles":float(s[i].std(-1,unbiased=False).mean()),
                                "silu_z_temporal_std_mean_over_channels":float(s[i].std(0,unbiased=False).mean()),
                                "pre_norm_rms":float(y[i].square().mean(-1).sqrt().mean()),
                                "gated_pre_norm_rms":float(gated[i].square().mean(-1).sqrt().mean()),
                                "plain_post_norm_rms":float(plain[i].square().mean(-1).sqrt().mean()),
                                "gated_post_norm_rms":float(transformed[i].square().mean(-1).sqrt().mean()),
                                "gated_vs_plain_cosine_mean":float(cosine[i].mean()),
                                "interpretation":"observed trained usage and geometry; not ablation or causal benefit"})
                    return capture
                def mixer_hook(layer):
                    def capture(mixer,args,out):
                        if "gate" not in mixer.compensators:
                            return
                        q = mixer.compensators["gate"](args[0]).float()
                        ratio = q.square().mean(-1).sqrt()/out.float().square().mean(-1).sqrt().clamp_min(1e-8)
                        for i,battery in enumerate(active["battery_id"]):
                            compensators.append({"variant":variant,"fold":fold,"seed":seed,"layer":layer,"battery_id":battery,
                                "gate_compensator_to_mixer_rms_ratio_mean":float(ratio[i].mean()),"interpretation":"nonzero use does not prove independent gain"})
                    return capture
                hooks = []
                for i,block in enumerate(model.base.mamba.blocks):
                    hooks.append(block.mixer.norm.register_forward_pre_hook(norm_hook(i)))
                    hooks.append(block.mixer.register_forward_hook(mixer_hook(i)))
                with torch.no_grad():
                    for raw in loader:
                        active = {k:raw[k] for k in ("battery_id","dataset")}
                        b = batch_device(raw,"cuda")
                        model(b["curves"],b["physical"],b["cycle_mask"],b["soh_prefix"])
                for h in hooks:
                    h.remove()
                print(f"REPLAY_PASS {variant}/{fold}/{seed}",flush=True)
                del model
        del data
    write_csv(OUT/"SELECTED_WEIGHT_REPLAY.csv",checks)
    write_csv(OUT/"GATE_NORMALIZATION_TRACES.csv",traces)
    write_csv(OUT/"GATE_COMPENSATOR_TRACES.csv",compensators)
    write_json(ROOT/"audit/M5_SELECTED_WEIGHT_REPLAY.json",{"status":"PASS","selected_cells":len(checks),"trace_rows":len(traces),
        "compensator_trace_rows":len(compensators),"per_battery_absolute_tolerance":1e-8,"precision":"FP32",
        "initial_state_identity":"PASS","wall_seconds":time.perf_counter()-started,"outer_test":"SEALED_NOT_RUN",
        "observed_gate_variation_does_not_prove_benefit":True})


if __name__ == "__main__":
    main()
