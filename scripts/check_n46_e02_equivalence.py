"""Prove the N46-E02 SOH MLP forward-interface repair is numerically inert.

CPU, two real source-train batches, exact old registered class from Git;
no validation/inner evaluation, no saved weights, no formal fit.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import n46_common as c

OLD_COMMIT = 'f1b88af1'


def sha_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def old_registered_class():
    source_bytes = git('show', f'{OLD_COMMIT}:scripts/n46_common.py')
    source = source_bytes.decode('utf-8')
    tree = ast.parse(source)
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SOHMLP')
    # Compile the unchanged class AST only. Importing the entire historical
    # script would execute unrelated dependency initialization and IO.
    namespace = {'nn': torch.nn}
    exec(compile(ast.Module(body=[definition], type_ignores=[]),
                 f'git:{OLD_COMMIT}:scripts/n46_common.py:SOHMLP', 'exec'), namespace)
    snippet = ast.get_source_segment(source, definition)
    return namespace['SOHMLP'], {
        'registered_commit': git('rev-parse', OLD_COMMIT).decode().strip(),
        'registered_common_blob_sha1': git('rev-parse', f'{OLD_COMMIT}:scripts/n46_common.py').decode().strip(),
        'registered_common_sha256': sha_bytes(source_bytes),
        'registered_SOHMLP_class_sha256': sha_bytes(snippet.encode()),
        'registered_class_source': snippet,
        'method': 'Git read-only exact SOHMLP class AST, no hand-edited replica',
    }


def cpu_hash(model):
    return c.thash(model.state_dict())


def compare_parameters(old, new):
    old_parameters, new_parameters = dict(old.named_parameters()), dict(new.named_parameters())
    assert old_parameters.keys() == new_parameters.keys()
    for name in old_parameters:
        assert torch.equal(old_parameters[name], new_parameters[name]), name


def main():
    out = ROOT / 'report/n46/N46_E02_EQUIVALENCE.json'
    receipt = {'status': 'RUNNING', 'engineering_amendment': 'N46-E02',
               'device': 'cpu', 'scope': 'SMOKE_ONLY / two real source-train batches',
               'formal_fits': 0, 'weights_saved': False, 'inner_evaluated': False,
               'source_validation_evaluated': False}
    started = time.time()
    try:
        torch.set_num_threads(4)
        original_class, provenance = old_registered_class()
        receipt['historical_implementation'] = provenance
        signature = list(inspect.signature(c.SOHMLP.forward).parameters)
        assert signature == ['self', 'physical', 'encoded_soh_prefix'], signature
        receipt['new_forward_parameters'] = signature
        task = c.contract()['screen']['tasks'][0]
        sets, split_audit, corpus, stats = c.load_task(task)
        train = sets['train']
        receipt['source_task'] = task
        receipt['split_audit'] = split_audit
        receipt['corpus_path'] = str(corpus.resolve())
        qidx = torch.as_tensor(c.old.n6.QUERY_INDICES, dtype=torch.long)
        torch.manual_seed(2024)
        construction_rng = torch.get_rng_state().clone()
        original = original_class()
        original_post_rng = torch.get_rng_state().clone()
        torch.set_rng_state(construction_rng)
        repaired = c.SOHMLP()
        assert torch.equal(original_post_rng, torch.get_rng_state())
        compare_parameters(original, repaired)
        assert cpu_hash(original) == cpu_hash(repaired)
        receipt['initial_state_sha256'] = cpu_hash(original)
        receipt['parameters'] = sum(p.numel() for p in repaired.parameters())
        receipt['constructor_parameters_and_rng_exact'] = True
        original.train()
        repaired.train()
        old_opt = torch.optim.AdamW(original.parameters(), lr=3e-4, weight_decay=1e-4)
        new_opt = torch.optim.AdamW(repaired.parameters(), lr=3e-4, weight_decay=1e-4)
        steps = []
        for step, offset in enumerate((0, 32), start=1):
            batch = train.batch(torch.arange(offset, offset + 32))
            prefix_only = {'physical': batch['physical'], 'soh_prefix': batch['soh_prefix']}
            assert set(prefix_only) == {'physical', 'soh_prefix'}
            old_opt.zero_grad(set_to_none=True)
            new_opt.zero_grad(set_to_none=True)
            rng = torch.get_rng_state().clone()
            old_query = original(prefix_only)
            old_post_rng = torch.get_rng_state().clone()
            torch.set_rng_state(rng)
            calls = []
            hook = repaired.register_forward_pre_hook(lambda module, args: calls.append(args))
            # The production helper is exercised with the normal complete
            # trainer batch. Its network must receive only two prefix tensors.
            result = c.forward(repaired, 'SOH_MLP', batch)
            hook.remove()
            new_query = result['queries']
            assert len(calls) == 1 and len(calls[0]) == 2
            assert calls[0][0] is batch['physical'] and calls[0][1] is batch['soh_prefix']
            assert all(torch.is_tensor(value) for value in calls[0])
            assert tuple(calls[0][0].shape) == (32, 100, 3)
            assert tuple(calls[0][1].shape) == (32, 100)
            assert torch.equal(old_post_rng, torch.get_rng_state())
            assert torch.equal(old_query, new_query)
            target, mask = batch['target'][:, qidx], batch['target_mask'][:, qidx]
            old_loss = c.safe_masked_mse(old_query, target, mask)
            new_loss = c.safe_masked_mse(new_query, target, mask)
            assert torch.equal(old_loss, new_loss)
            old_loss.backward()
            new_loss.backward()
            old_params, new_params = dict(original.named_parameters()), dict(repaired.named_parameters())
            for name in old_params:
                assert old_params[name].grad is not None and new_params[name].grad is not None
                assert torch.equal(old_params[name].grad, new_params[name].grad), name
                assert bool(torch.isfinite(new_params[name].grad).all())
            torch.nn.utils.clip_grad_norm_(original.parameters(), 1.)
            torch.nn.utils.clip_grad_norm_(repaired.parameters(), 1.)
            old_opt.step()
            new_opt.step()
            compare_parameters(original, repaired)
            old_hash, new_hash = cpu_hash(original), cpu_hash(repaired)
            assert old_hash == new_hash
            steps.append({'step': step, 'batch_size': 32, 'source_battery_ids': train.ids[offset:offset + 32],
                          'forward_outputs_bitwise_equal': True, 'loss_bitwise_equal': True,
                          'all_parameter_gradients_bitwise_equal': True,
                          'post_forward_dropout_rng_bitwise_equal': True,
                          'post_AdamW_state_sha256_old': old_hash,
                          'post_AdamW_state_sha256_new': new_hash,
                          'actual_network_forward_argument_shapes': [[32, 100, 3], [32, 100]],
                          'network_forward_receives_future_objects': False})
        receipt['steps'] = steps
        receipt['new_common_sha256'] = c.sha(ROOT / 'scripts/n46_common.py')
        receipt['test_script_sha256'] = c.sha(Path(__file__))
        receipt['result'] = 'Exact interface-only repair: initial parameters, RNG, predictions, losses, gradients and two AdamW updates unchanged.'
        receipt['status'] = 'PASS'
    except BaseException:
        receipt['status'] = 'FAILED'
        receipt['traceback'] = traceback.format_exc()
        raise
    finally:
        receipt['wall_seconds'] = time.time() - started
        c.jwrite(out, receipt)
        print(json.dumps({'status': receipt['status'], 'receipt': str(out),
                          'test_script_sha256': c.sha(Path(__file__))}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
