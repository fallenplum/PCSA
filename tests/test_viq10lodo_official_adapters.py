"""Finite engineering checks. No optimizer updates and no real cell data."""
from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.viq10lodo.bmf_ic2ml import (
    DEFAULT_SOURCE_ROOT, BatteryMFormerVIQ, IC2MLVIQ, SOURCE_IDENTITIES,
)


class OfficialVIQAdaptersTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        for name, identity in SOURCE_IDENTITIES.items():
            for relative in identity["files"]:
                if not (DEFAULT_SOURCE_ROOT / name / relative).exists():
                    raise unittest.SkipTest("Pinned official source cache is not installed")
        torch.manual_seed(781)
        cls.raw = torch.randn(1, 100, 2, 150, 3)
        cls.mask = torch.ones(1, 100, 2, 150, dtype=torch.bool)

    def models(self):
        for constructor in (
            lambda: BatteryMFormerVIQ([0., 0., 0.], [1., 1., 1.]),
            IC2MLVIQ,
        ):
            torch.manual_seed(419)
            yield constructor()

    def test_native_query_heads_and_explicit_deployment_signature(self):
        for model in self.models():
            model.eval()
            with torch.no_grad():
                result = model(self.raw, self.mask)
            self.assertEqual(result["queries"].shape, (1, 128))
            self.assertEqual(result["anchor"].shape, (1,))
            self.assertTrue(torch.isfinite(result["queries"]).all())
            self.assertEqual(tuple(inspect.signature(model.forward).parameters), ("raw", "point_mask"))
            self.assertEqual(model.config["pred_len"] if isinstance(model, BatteryMFormerVIQ)
                             else model.config["horizon"], 128)

    def test_cutoff_and_invalid_nan_isolation(self):
        mask = self.mask.clone()
        mask[:, 40:] = False
        changed = self.raw.clone()
        changed[:, 40:] = torch.nan
        for model in self.models():
            model.eval()
            with torch.no_grad():
                first = model(self.raw, mask)
                second = model(changed, mask)
            torch.testing.assert_close(first["queries"], second["queries"], rtol=0, atol=0)
            torch.testing.assert_close(first["anchor"], second["anchor"], rtol=0, atol=0)

    def test_all_missing_forward_is_finite(self):
        missing = torch.zeros_like(self.mask)
        values = torch.full_like(self.raw, torch.nan)
        for model in self.models():
            model.eval()
            with torch.no_grad():
                result = model(values, missing)
            self.assertTrue(torch.isfinite(result["queries"]).all())
            self.assertTrue(torch.isfinite(result["anchor"]).all())

    def test_bmf_source_auxiliary_masks_and_output_gradients(self):
        model = BatteryMFormerVIQ([0., 0., 0.], [1., 1., 1.]).train()
        result = model(self.raw, self.mask)
        target = torch.rand(1, 128)
        mask = torch.ones_like(target, dtype=torch.bool)
        mask[:, 51:] = False
        target[:, 51:] = torch.nan
        terms = model.training_auxiliary(result, {"query_target": target, "query_mask": mask})
        self.assertEqual(terms["recovery_count"], 51)
        self.assertEqual(terms["alignment_count"], 1)
        clean = torch.where(mask, target, 0.)
        loss = (result["queries"] - torch.rand_like(result["queries"])).square().sum()
        loss = loss + result["anchor"].square().sum()
        loss = loss + 100 * terms["recovery_sum"] / 51 + 10 * terms["alignment_sum"]
        loss.backward()
        gradient = model.base.output_extrapolation.weight.grad
        self.assertTrue((gradient.abs().sum(-1) > 0).all())
        self.assertGreater(float(model.anchor_projection.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.base.trajectory_encoder.linear1.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.base.trajectory_decoder.weight.grad.abs().sum()), 0.)
        self.assertFalse(hasattr(model.base, "aging_condition_embed"))
        self.assertFalse(hasattr(model.base, "life_predictor"))

    def test_bmf_empty_source_auxiliary_has_zero_support(self):
        model = BatteryMFormerVIQ([0., 0., 0.], [1., 1., 1.]).train()
        result = model(self.raw, self.mask)
        terms = model.training_auxiliary(result, {
            "query_target": torch.full((1, 128), torch.nan),
            "query_mask": torch.zeros(1, 128, dtype=torch.bool),
        })
        self.assertEqual(terms["recovery_count"], 0)
        self.assertEqual(terms["alignment_count"], 0)
        self.assertEqual(float(terms["recovery_sum"]), 0.)
        self.assertEqual(float(terms["alignment_sum"]), 0.)

    def test_ic_native_auxiliary_branches_and_singleton_attention(self):
        model = IC2MLVIQ().train()
        result = model(self.raw, self.mask)
        history = torch.rand(1, 100)
        history_mask = torch.ones(1, 100, dtype=torch.bool)
        history_mask[:, 60:] = False
        history[:, 60:] = torch.nan
        terms = model.training_auxiliary(result, {
            "history_soh": history, "history_mask": history_mask,
            "rul": torch.tensor([5.]), "rul_mask": torch.tensor([True]),
        })
        self.assertEqual(terms["history_count"], 60)
        self.assertEqual(terms["rul_count"], 1)
        loss = (result["queries"] - torch.rand_like(result["queries"])).square().mean()
        loss = loss + result["anchor"].square().mean()
        loss = loss + terms["history_sum"] / 60 + .5 * terms["rul_sum"]
        loss.backward()
        self.assertTrue((model.base.trajectory_predictor[-1].weight.grad.abs().sum(-1) > 0).all())
        for parameter in (model.anchor_projection.weight, model.base.soh_predictor[-1].weight,
                          model.base.RUL_predictor[-1].weight,
                          model.base.intraintercycle_embedding[0].branch1[0].weight):
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)
        # This zero derivative follows from the one-key original author graph.
        # It is retained and reported, rather than silently repaired.
        self.assertEqual(float(model.base.cross_attention.query.weight.grad.abs().sum()), 0.)
        self.assertEqual(float(model.base.cross_attention.key.weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.base.cross_attention.value.weight.grad.abs().sum()), 0.)
        self.assertFalse(hasattr(model.base, "norm2"))

    def test_state_restore_and_eval_batch_partition(self):
        raw = torch.cat((self.raw, self.raw * 0.7), dim=0)
        mask = self.mask.expand(2, -1, -1, -1)
        for model in self.models():
            model.eval()
            with torch.no_grad():
                whole = model(raw, mask)
                parts = [model(raw[i:i + 1], mask[i:i + 1]) for i in range(2)]
            torch.testing.assert_close(whole["queries"], torch.cat([p["queries"] for p in parts]),
                                       atol=2e-6, rtol=2e-5)
            saved = {key: value.detach().clone() for key, value in model.state_dict().items()}
            with torch.no_grad():
                next(model.parameters()).add_(0.1)
            model.load_state_dict(saved, strict=True)
            with torch.no_grad():
                restored = model(raw, mask)
            torch.testing.assert_close(whole["queries"], restored["queries"], atol=0, rtol=0)
            torch.testing.assert_close(whole["anchor"], restored["anchor"], atol=0, rtol=0)

    def test_eval_forbids_source_auxiliary(self):
        for model in self.models():
            model.eval()
            with self.assertRaisesRegex(RuntimeError, "FORBIDDEN"):
                model.training_auxiliary({}, {})


if __name__ == "__main__":
    unittest.main()
