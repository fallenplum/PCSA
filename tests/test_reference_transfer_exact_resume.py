"""Artificial state loading and literal numerical-body checks; zero steps."""
import ast
import copy
import importlib.util
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/autonomous_research_20261020"))
import reference_transfer_exact_resume as e


@pytest.mark.parametrize("epoch,best,expected", [(29,29,30),(29,19,41),(40,40,41)])
def test_checkpoint_after_epoch_write_executes_original_patience_before_loop(epoch, best, expected):
    assert e.resume_epoch_start({"epoch": epoch, "best_epoch": best}) == expected


def test_invalid_checkpoint_cursor_stops():
    with pytest.raises(RuntimeError, match="INVALID_SAVED"):
        e.resume_epoch_start({"epoch": 29, "best_epoch": 30})


def test_generated_continuation_preserves_every_numerical_batch_byte():
    frozen, generated = e.build_resume_source()
    assert e.numerical_batch_body(frozen) == e.numerical_batch_body(generated)
    assert generated.count("optimizer.step()") == frozen.count("optimizer.step()") == 1
    assert 'range(_resume_epoch_start(_resume_checkpoint), 41)' in generated
    assert '"ENGINEERING_RESUME_CLAIM.json").open("x"' in generated
    assert 'history, orders = copy.deepcopy(_resume_checkpoint["history"])' in generated
    ast.parse(generated)
    assert e.generated_identity()["batch_body_literal_equal"]


def test_source_splice_refuses_unexpected_or_ambiguous_frozen_program():
    with pytest.raises(RuntimeError, match="SPLICE_NOT_UNIQUE"):
        e.splice_once("xx", "x", "y")


def test_state_restore_preserves_manually_constructed_moments_and_four_rngs_without_step():
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    # Artificial slots: no training, backward, or optimizer.step occurred.
    for parameter in model.parameters():
        optimizer.state[parameter] = {"step": torch.tensor(319.),
            "exp_avg": torch.full_like(parameter, .2), "exp_avg_sq": torch.full_like(parameter, .3)}
    generator = torch.Generator().manual_seed(42)
    checkpoint = {"model_state": copy.deepcopy(model.state_dict()),
                  "model_state_sha256": e.original.c.old.state_sha(model),
                  "optimizer_state": copy.deepcopy(optimizer.state_dict()),
                  "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                          "torch": torch.get_rng_state(), "shuffle_generator": generator.get_state()},
                  "epoch": 29, "best_epoch": 29, "attempt": {"optimizer_updates": 319}}
    reference = torch.Generator(); reference.set_state(checkpoint["rng"]["shuffle_generator"])
    expected = torch.randperm(37, generator=reference)
    with torch.no_grad():
        for parameter in model.parameters(): parameter.fill_(0)
    random.random(); np.random.rand(); torch.rand(1); torch.randperm(37, generator=generator)
    result = e.restore_training_state(model, optimizer, generator, checkpoint)
    assert result["model_state_exact"] and result["optimizer_state_exact"]
    assert result["optimizer_steps_replayed"] == 0 and result["next_epoch"] == 30
    assert torch.equal(torch.randperm(37, generator=generator), expected)


def test_compiling_registered_resumer_does_not_change_original_function_or_run_it():
    before = e.original.train_neural
    resumer = e.create_resumer({}, {}, lambda *args: pytest.fail("cursor guard executed during compile"))
    assert resumer.__name__ == "resume_neural" and e.original.train_neural is before
