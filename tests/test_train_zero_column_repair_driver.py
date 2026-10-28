"""Source-only selection integration, without prediction or optimizer calls."""
import pytest
from scripts.train_zero_column_repair import driver, readout


@pytest.mark.parametrize("failed", (False, True))
def test_layered_source_seal_matches_all_32_readout_identities(tmp_path, monkeypatch, failed):
    units=[]
    for split in ("G1", "G2"):
        for seed in (42, 3407):
            for arm in ("Summary-MLP-NM", "Summary-MLP-AM"):
                units.append(dict(split=split,seed=seed,arm=arm,model=arm,
                    unit_id=f"{split}__{arm}__seed{seed}",guard_sha256="guard",
                    action="REBUILD" if split=="G1" else "REUSE"))
    historical=dict(status="COMPLETE",selected_checkpoint_sha256="old_checkpoint",
        selected_state_sha256="old_state",best_step=100,best_validation_event_id="old_event")
    monkeypatch.setattr(driver.c,"read",lambda path: historical)
    nn=[dict(u,status="FAILED" if failed and i==0 else "COMPLETE",
        selected_checkpoint_sha256="guard_checkpoint",selected_state_sha256="guard_state",
        best_step=125,best_validation_event_id="guard_event") for i,u in enumerate(units)]
    ridges=[dict(split=split,seed=None,model="Ridge-"+family,status="COMPLETE",
        coefficient_sha256="coefficients",old_selected_index=1,old_selected_alpha=10.,
        selected_index=1,selected_alpha=10.,FULL_guard_j0_sha256="guard_columns",selection_action="REUSE")
        for split in ("G1","G2") for family in ("S+M","A+M")]
    rows=driver.layered_selection_units({"pipeline_units":units},nn,ridges)
    assert len(rows)==32
    assert {readout.identity(row) for row in rows}==readout.registered_units()
    assert sum(row["status"]=="FAILED" for row in rows)==int(failed)
    path=tmp_path/"selection.json"
    readout.write(path,{"status":"COMPLETE","units":rows})
    specs=[dict(row,status="READOUT_FAILED",failure_reason="TRAINING_FAILED")
        if row["status"]=="FAILED" else dict(row) for row in rows]
    readout.validate_selection(path,readout.sha(path),specs)
