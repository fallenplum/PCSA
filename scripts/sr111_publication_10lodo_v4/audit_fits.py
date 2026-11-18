"""Replay source-only batch and selection accounting before target evaluation."""
from hashlib import sha256
import json

import numpy as np

from scripts.mamba_flow_fair_confirmation.train import epoch_order
from scripts.signal_only_4lodo_epo.metrics import score
from . import common as c
from .reuse import write_csv


def audit():
    lock = c.verify_lock()
    packs, rows = {}, []
    for unit in c.units():
        fold, name, seed = (unit[key] for key in ("fold", "name", "seed"))
        fit = c.read(c.PUBLIC / "fits" / f"{name}.json")
        root = c.PRIVATE / "fits" / name
        history = c.read(root / "history.json")
        count = fit["successful_updates"]
        assert [h["update"] for h in history] == list(range(100, count + 1, 100))
        best, best_update, stale, stopping = float("inf"), None, 0, 4000
        for point in history:
            update = point["update"]
            risk = point["source_validation"]["full"]["point_MAPE"]
            improvement = risk < best - 1e-12
            if improvement:
                best, best_update = risk, update
            stale = 0 if improvement or update <= 1500 else stale + 1
            assert point["selected"] == improvement and point["stale"] == stale
            if update >= 2500 and stale >= 10:
                stopping = update
                break
        assert best_update == fit["selected_update"] and count == stopping
        with np.load(root / "source_validation.npz", allow_pickle=False) as data:
            replay, _ = score(data["prediction"], data["target_encoded"], data["score_mask"],
                              data["domains"], data["ids"])
        assert abs(replay["full"]["point_MAPE"] - best) < 1e-12
        if fold not in packs:
            path = c.PRIVATE / "data" / fold / "train.npz"
            assert c.sha(path) == lock["source_roles"][f"{fold}/train"]["archive_sha256"]
            with np.load(path, allow_pickle=False) as pack:
                packs[fold] = (pack["loss_mask"][:, c.QUERY - 1], pack["capacity_state"])
        queries, capacity = packs[fold]
        events = [json.loads(line) for line in (root / "EXECUTION_LEDGER.jsonl").read_text().splitlines()]
        commits = [e for e in events if e.get("event") == "STEP_COMMIT"]
        assert [step["update"] for step in commits] == list(range(1, count + 1))
        cursor, epoch, samples, query_visits = 0, 1, 0, 0
        order = epoch_order(len(queries), seed, epoch)
        for step in commits:
            batch = order[cursor:cursor + 32]
            cutoff = (40, 60, 80)[(step["update"] - 1) % 3]
            assert step["auxiliary_cutoff"] == cutoff
            assert step["batch_sha256"] == sha256(batch.astype(np.int64).tobytes()).hexdigest()
            assert step["samples"] == len(batch)
            assert step["query_denominator"] == int(queries[batch].sum())
            assert step["anchor_denominator"] == int((capacity[batch, 99] == 1).sum())
            assert step["auxiliary_anchor_denominator"] == int((capacity[batch, cutoff - 1] == 1).sum())
            assert step["diagnostic_cell_denominator"] == 0
            samples += len(batch)
            query_visits += step["query_denominator"]
            cursor += len(batch)
            if cursor == len(queries):
                cursor, epoch = 0, epoch + 1
                order = epoch_order(len(queries), seed, epoch)
        state = fit["runtime"]
        assert samples == fit["sample_presentations"]
        assert query_visits == state["main_future_label_visits"] == state["auxiliary_future_label_visits"]
        assert fit["build"]["initial_state_sha256"] == lock["initializations"][str(seed)]["initial_state_sha256"]
        assert fit["environment"]["precision"] == "FP32" and fit["target_label_reads"] == 0
        failure_path = root / "FAILURES.jsonl"
        rows.append(dict(name=name, fold=fold, seed=seed, status="PASS", platform=fit["environment"]["system"],
                         GPU=fit["environment"]["GPU"], successful_updates=count, selected_update=best_update,
                         source_point_MAPE=best, samples=samples, main_future_label_visits=query_visits,
                         auxiliary_future_label_visits=query_visits,
                         main_anchor_label_visits=state["main_anchor_label_visits"],
                         auxiliary_anchor_label_visits=state["auxiliary_anchor_label_visits"],
                         training_seconds=state["training_seconds"], validation_seconds=state["validation_seconds"],
                         checkpoint_seconds=state["checkpoint_seconds"], cuda_event_seconds=state["cuda_event_seconds"],
                         recoveries=state["recoveries"],
                         failure_records=len(failure_path.read_text().splitlines()) if failure_path.exists() else 0))
    assert len(rows) == 30 and sum(row["successful_updates"] for row in rows) <= 120000
    path = c.PUBLIC / "RUNS.csv"
    write_csv(path, rows)
    source_query_max = {fold: int(c.QUERY[query_mask.any(0)].max())
                        for fold, (query_mask, _) in packs.items()}
    c.write(c.REPORT / "SOURCE_EXECUTION_AUDIT.json", dict(status="PASS", units=len(rows),
        successful_updates=sum(row["successful_updates"] for row in rows), runs_sha256=c.sha(path),
        source_max_supervised_query=source_query_max,
        selected_checkpoint_rule_replayed=True, original_batch_order_and_denominators_replayed=True,
        source_risk_replayed_from_saved_arrays=True, debug_optimizer_updates=0,
        target_label_decodes=0))
    print("SOURCE_EXECUTION_AUDIT_PASS", len(rows), flush=True)


if __name__ == "__main__":
    audit()
