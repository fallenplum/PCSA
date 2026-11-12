"""Finite CPU tensor checks for the F0 federated operators, without real data."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
import torch

import algorithms as a


TASK = Path(__file__).resolve().parents[1]
OBSERVED = {"synthetic_optimizer_steps": 0}


class Toy(torch.nn.Module):
    def __init__(self, dtype=torch.float64):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([.35, -.2], dtype=dtype))
        self.bias = torch.nn.Parameter(torch.tensor([.1], dtype=dtype))

    def forward(self, features):
        return features @ self.weight + self.bias


def data(dtype=torch.float64):
    return {
        "a": (torch.tensor([[1., 2.], [2., -1.]], dtype=dtype), torch.tensor([.5, -.2], dtype=dtype)),
        "b": (torch.tensor([[.1, -1.], [2., 3.], [-1., .8]], dtype=dtype), torch.tensor([.3, .9, -.7], dtype=dtype)),
        "c": (torch.tensor([[1.2, -.4]], dtype=dtype), torch.tensor([.4], dtype=dtype)),
    }


def loss(model, samples):
    features, labels = samples
    return (model(features) - labels).square().mean()


def step(model, optimizer, samples, algorithm="FEDAVG", **kwargs):
    optimizer.zero_grad(set_to_none=True)
    loss(model, samples).backward()
    original = OrderedDict((name, value.grad.detach().clone()) for name, value in model.named_parameters())
    a.apply_gradient_correction(a.active_parameters(model), algorithm=algorithm, **kwargs)
    optimizer.step()
    OBSERVED["synthetic_optimizer_steps"] += 1
    return original


def max_difference(left, right):
    return max(float((left[name] - right[name]).abs().max()) for name in left)


class AlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def assert_state_close(self, actual, expected, tolerance=1e-12):
        self.assertEqual(set(actual), set(expected))
        self.assertLessEqual(max_difference(actual, expected), tolerance)

    def test_unequal_sample_weight_E1_matches_one_central_step(self):
        for dtype, tolerance in ((torch.float64, 1e-14), (torch.float32, 1e-7)):
            clients = data(dtype)
            central = Toy(dtype)
            start = a.parameter_snapshot(a.active_parameters(central))
            weights = a.sample_weights({name: len(samples[0]) for name, samples in clients.items()})
            accumulator = a.WeightedDeltaAccumulator(start, weights)
            for client, samples in clients.items():
                local = Toy(dtype)
                a.load_parameters_(a.active_parameters(local), start)
                optimizer = a.make_sgd(a.active_parameters(local), .05)
                step(local, optimizer, samples)
                accumulator.add(client, a.parameter_delta(start, a.active_parameters(local)))
            federated = a.add_named(start, accumulator.finish())
            optimizer = a.make_sgd(a.active_parameters(central), .05)
            optimizer.zero_grad(set_to_none=True)
            torch.cat([central(samples[0]) - samples[1] for samples in clients.values()]).square().mean().backward()
            a.apply_gradient_correction(a.active_parameters(central), algorithm="FEDAVG")
            optimizer.step()
            OBSERVED["synthetic_optimizer_steps"] += 1
            self.assert_state_close(federated, a.active_parameters(central), tolerance)
            OBSERVED["E1_central_max_abs_difference_" + str(dtype)] = max_difference(federated, a.active_parameters(central))

    def test_identical_clients_recover_multiple_central_steps(self):
        central = Toy()
        start = a.parameter_snapshot(a.active_parameters(central))
        samples = data()["a"]
        weights = a.sample_weights({"a": 2, "b": 7, "c": 3})
        accumulator = a.WeightedDeltaAccumulator(start, weights)
        for client in weights:
            local = Toy()
            a.load_parameters_(a.active_parameters(local), start)
            optimizer = a.make_sgd(a.active_parameters(local), .04)
            for _ in range(5):
                step(local, optimizer, samples)
            accumulator.add(client, a.parameter_delta(start, a.active_parameters(local)))
        optimizer = a.make_sgd(a.active_parameters(central), .04)
        for _ in range(5):
            step(central, optimizer, samples)
        self.assert_state_close(a.add_named(start, accumulator.finish()), a.active_parameters(central))

    def test_zero_mu_fedprox_equals_fedavg(self):
        average, proximal = Toy(), Toy()
        start = a.parameter_snapshot(a.active_parameters(average))
        avg_optimizer = a.make_sgd(a.active_parameters(average), .04)
        prox_optimizer = a.make_sgd(a.active_parameters(proximal), .04)
        for _ in range(5):
            step(average, avg_optimizer, data()["b"])
            step(proximal, prox_optimizer, data()["b"], algorithm="FEDPROX", server_parameters=start, mu=0.)
        self.assert_state_close(a.active_parameters(average), a.active_parameters(proximal), 0.)

    def test_fedprox_gradient_matches_explicit_proximal_objective(self):
        manual, corrected = Toy(), Toy()
        origin = a.parameter_snapshot(a.active_parameters(manual))
        with torch.no_grad():
            manual.weight.add_(.25)
            corrected.weight.add_(.25)
        for value in (manual, corrected):
            value.zero_grad(set_to_none=True)
        explicit = loss(manual, data()["c"])
        explicit = explicit + (.7 / 2) * sum((value - origin[name]).square().sum()
                                            for name, value in manual.named_parameters())
        explicit.backward()
        loss(corrected, data()["c"]).backward()
        a.apply_gradient_correction(a.active_parameters(corrected), algorithm="FEDPROX",
                                    server_parameters=origin, mu=.7)
        self.assert_state_close({name: value.grad for name, value in manual.named_parameters()},
                                {name: value.grad for name, value in corrected.named_parameters()})

    def test_scaffold_gradient_sign_and_optionII_raw_gradient_mean(self):
        model = Toy()
        parameters = a.active_parameters(model)
        start = a.parameter_snapshot(parameters)
        ci = {name: torch.full_like(value, .11) for name, value in start.items()}
        control = {name: torch.full_like(value, -.07) for name, value in start.items()}
        model.zero_grad(set_to_none=True)
        loss(model, data()["a"]).backward()
        original = {name: value.grad.detach().clone() for name, value in parameters.items()}
        a.apply_gradient_correction(parameters, algorithm="SCAFFOLD", client_control=ci, server_control=control)
        for name, value in parameters.items():
            torch.testing.assert_close(value.grad, original[name] - ci[name] + control[name], atol=0., rtol=0.)
        optimizer = a.make_sgd(parameters, .035)
        raw_sum = a.zeros_like(start)
        for _ in range(4):
            raw = step(model, optimizer, data()["a"], algorithm="SCAFFOLD", client_control=ci, server_control=control)
            for name in raw:
                raw_sum[name].add_(raw[name], alpha=.25)
        updated = a.scaffold_option_ii(start, parameters, ci, control, steps=4, lr=.035)
        self.assert_state_close(updated, raw_sum, 2e-15)
        OBSERVED["option_ii_vs_mean_raw_gradient_max_abs_difference"] = max_difference(updated, raw_sum)

    def test_sample_weighted_scaffold_control_invariant_across_rounds(self):
        clients = data()
        weights = a.sample_weights({name: len(samples[0]) for name, samples in clients.items()})
        server = a.parameter_snapshot(a.active_parameters(Toy()))
        controls = {client: {name: torch.full_like(value, .03 * (index + 1))
                             for name, value in server.items()}
                    for index, client in enumerate(clients)}
        control = a.weighted_controls(controls, weights)
        errors = []
        for _ in range(4):
            theta_delta = a.WeightedDeltaAccumulator(server, weights)
            control_delta = a.WeightedDeltaAccumulator(control, weights)
            next_controls = {}
            for client, samples in clients.items():
                local = Toy()
                parameters = a.active_parameters(local)
                a.load_parameters_(parameters, server)
                optimizer = a.make_sgd(parameters, .03)
                for _ in range(3):
                    step(local, optimizer, samples, algorithm="SCAFFOLD", client_control=controls[client], server_control=control)
                updated = a.scaffold_option_ii(server, parameters, controls[client], control, steps=3, lr=.03)
                theta_delta.add(client, a.parameter_delta(server, parameters))
                control_delta.add(client, a.parameter_delta(controls[client], updated))
                next_controls[client] = updated
            server = a.add_named(server, theta_delta.finish())
            control = a.add_named(control, control_delta.finish())
            controls = next_controls
            errors.append(a.weighted_control_error(control, controls, weights))
        self.assertLess(max(errors), 1e-14)
        # Unequal-client weighting differs from the paper's uniform mean.
        uniform = a.weighted_controls(controls, {name: 1 / 3 for name in controls})
        self.assertGreater(max_difference(control, uniform), .01)
        OBSERVED["weighted_scaffold_control_invariant_max_abs_errors"] = errors
        OBSERVED["uniform_control_mean_difference_in_unequal_client_case"] = max_difference(control, uniform)

    def test_zero_controls_E1_scaffold_recovers_fedavg_and_global_gradient(self):
        samples = data()
        weights = a.sample_weights({name: len(value[0]) for name, value in samples.items()})
        server = a.parameter_snapshot(a.active_parameters(Toy()))
        zero = a.zeros_like(server)
        avg_sum = a.WeightedDeltaAccumulator(server, weights)
        scaffold_sum = a.WeightedDeltaAccumulator(server, weights)
        control_sum = a.WeightedDeltaAccumulator(server, weights)
        gradients = a.WeightedDeltaAccumulator(server, weights)
        for client, sample in samples.items():
            average, scaffold = Toy(), Toy()
            avg_parameters, sc_parameters = a.active_parameters(average), a.active_parameters(scaffold)
            step(average, a.make_sgd(avg_parameters, .04), sample)
            raw = step(scaffold, a.make_sgd(sc_parameters, .04), sample, algorithm="SCAFFOLD",
                       client_control=zero, server_control=zero)
            avg_sum.add(client, a.parameter_delta(server, avg_parameters))
            scaffold_sum.add(client, a.parameter_delta(server, sc_parameters))
            control_sum.add(client, a.scaffold_option_ii(server, sc_parameters, zero, zero, steps=1, lr=.04))
            gradients.add(client, raw)
        self.assert_state_close(avg_sum.finish(), scaffold_sum.finish(), 0.)
        self.assert_state_close(control_sum.finish(), gradients.finish(), 2e-15)

    def test_optimizer_excludes_declared_unused_frozen_parameters_and_buffers(self):
        model = Toy()
        model.unused = torch.nn.Parameter(torch.ones(3, dtype=torch.float64))
        model.frozen = torch.nn.Parameter(torch.ones(5, dtype=torch.float64), requires_grad=False)
        model.register_buffer("statistic", torch.ones(2, dtype=torch.float64))
        before_unused = model.unused.detach().clone()
        before_frozen = model.frozen.detach().clone()
        before_buffer = model.statistic.clone()
        parameters = a.active_parameters(model, exclude_names=("unused",))
        self.assertEqual(set(parameters), {"weight", "bias"})
        optimizer = a.make_sgd(parameters, .03)
        self.assertEqual({id(value) for value in optimizer.param_groups[0]["params"]},
                         {id(model.weight), id(model.bias)})
        options = optimizer.param_groups[0]
        self.assertEqual(options["momentum"], 0.)
        self.assertEqual(options["weight_decay"], 0.)
        optimizer.zero_grad(set_to_none=True)
        loss(model, data()["a"]).backward()
        a.apply_gradient_correction(parameters, algorithm="FEDAVG")
        optimizer.step()
        OBSERVED["synthetic_optimizer_steps"] += 1
        self.assertTrue(torch.equal(model.unused, before_unused))
        self.assertTrue(torch.equal(model.frozen, before_frozen))
        self.assertTrue(torch.equal(model.statistic, before_buffer))
        self.assertEqual(len(optimizer.state), 0)
        self.assertEqual(set(a.parameter_snapshot(parameters)), {"weight", "bias"})

    def test_transport_clones_streaming_aggregation_and_input_immutability(self):
        model = Toy()
        parameters = a.active_parameters(model)
        start = a.parameter_snapshot(parameters)
        saved = a.parameter_snapshot(start)
        with torch.no_grad():
            model.weight.add_(1.)
        self.assert_state_close(start, saved, 0.)
        delta = a.parameter_delta(start, parameters)
        acc = a.WeightedDeltaAccumulator(start, {"a": .25, "b": .75})
        acc.add("a", delta)
        for value in delta.values():
            value.zero_()
        acc.add("b", delta)
        output = acc.finish()
        torch.testing.assert_close(output["weight"], torch.full_like(output["weight"], .25))
        self.assertEqual(len(acc.total), 0)
        self.assert_state_close(start, saved, 0.)
        zero = a.zeros_like(start)
        _ = a.scaffold_option_ii(start, parameters, zero, zero, steps=3, lr=.1)
        self.assert_state_close(start, saved, 0.)
        self.assertTrue(all(not value.requires_grad and value.device.type == "cpu" for value in output.values()))

    def test_invalid_transport_schedule_weights_and_missing_grad_fail_closed(self):
        parameters = a.active_parameters(Toy())
        start = a.parameter_snapshot(parameters)
        zero = a.zeros_like(parameters)
        with self.assertRaisesRegex(ValueError, "POSITIVE_INTEGER_CLIENT_SAMPLE_COUNTS_REQUIRED"):
            a.sample_weights({"a": 0})
        with self.assertRaisesRegex(ValueError, "CLIENT_WEIGHTS_MUST_SUM_TO_ONE"):
            a.WeightedDeltaAccumulator(start, {"a": .5})
        with self.assertRaisesRegex(ValueError, "POSITIVE_FINITE_CLIENT_WEIGHTS_REQUIRED"):
            a.WeightedDeltaAccumulator(start, {"a": -1., "b": 2.})
        acc = a.WeightedDeltaAccumulator(start, {"a": .5, "b": .5})
        acc.add("a", zero)
        with self.assertRaisesRegex(ValueError, "UNKNOWN_OR_DUPLICATE_CLIENT_DELTA"):
            acc.add("a", zero)
        with self.assertRaisesRegex(ValueError, "ALL_CLIENT_DELTAS_EXACTLY_ONCE_REQUIRED"):
            acc.finish()
        with self.assertRaisesRegex(ValueError, "ACTIVE_PARAMETER_MISSING_TASK_GRADIENT"):
            a.apply_gradient_correction(parameters, algorithm="FEDAVG")
        with self.assertRaisesRegex(ValueError, "POSITIVE_INTEGER_SUCCESSFUL_LOCAL_STEPS_REQUIRED"):
            a.scaffold_option_ii(start, start, zero, zero, steps=0, lr=.1)
        with self.assertRaisesRegex(ValueError, "POSITIVE_FINITE_CONSTANT_LEARNING_RATE_REQUIRED"):
            a.scaffold_option_ii(start, start, zero, zero, steps=1, lr=0.)
        with self.assertRaisesRegex(ValueError, "NAMED_TENSOR_KEYS_DIFFER"):
            a.add_named(start, {"wrong": torch.ones(2)})
        changed = dict(start)
        changed["weight"] = changed["weight"].float()
        with self.assertRaisesRegex(ValueError, "NAMED_TENSOR_SHAPE_OR_DTYPE_DIFFERS"):
            a.add_named(start, changed)
        changed = a.parameter_snapshot(start)
        changed["weight"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "FINITE_TENSORS_REQUIRED"):
            a.add_named(start, changed)
        with self.assertRaisesRegex(ValueError, "UNKNOWN_EXCLUDED_PARAMETER"):
            a.active_parameters(Toy(), exclude_names=("unknown",))
        with self.assertRaisesRegex(ValueError, "PROX_MU_ONLY_VALID_FOR_FEDPROX"):
            a.apply_gradient_correction(parameters, algorithm="FEDAVG", mu=.1)


if __name__ == "__main__":
    outcome = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(AlgorithmTests))
    report = dict(status="PASS" if outcome.wasSuccessful() else "FAIL", tests=outcome.testsRun,
                  failures=len(outcome.failures), errors=len(outcome.errors), observations=OBSERVED,
                  actual_battery_inputs_read=0, actual_labels_read=0,
                  actual_checkpoints_loaded=0, actual_formal_optimizer_updates=0,
                  server_calls=0, original_model_code_modified=False,
                  algorithm_code_sha256=hashlib.sha256((TASK / "scripts/algorithms.py").read_bytes()).hexdigest(),
                  test_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    directory = TASK / "report"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "ALGORITHMS_SYNTHETIC_ACCEPTANCE.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    raise SystemExit(0 if outcome.wasSuccessful() else 1)
