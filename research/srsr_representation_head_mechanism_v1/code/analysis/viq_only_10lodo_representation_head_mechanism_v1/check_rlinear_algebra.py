"""Synthetic FP64 verification of the existing eval RLinear expansion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def check():
    rng = np.random.default_rng(20261112)
    length, channels, outputs = 100, 1200, 129
    weight = rng.normal(0.0, 0.1, (outputs, length))
    temporal_bias = rng.normal(0.0, 0.2, outputs)
    readout = rng.normal(0.0, channels ** -0.5, channels)
    readout_bias = float(rng.normal())
    gamma = rng.uniform(0.2, 2.0, channels)
    gamma[::7] *= -1
    beta = rng.normal(0.0, 0.3, channels)
    epsilon = 1e-5
    cases = []
    for cutoff in (40, 60, 80, 100):
        features = rng.normal(0.4, 1.3, (2, length, channels))
        allowed = np.arange(length)[None, :, None] < cutoff
        features = np.where(allowed, features, 0.0)
        mean = features.mean(axis=1, keepdims=True)
        deviation = np.sqrt(features.var(axis=1, keepdims=True) + epsilon)
        normalized = (features - mean) / deviation * gamma + beta
        temporal = np.einsum('ht,btc->bhc', weight, normalized) + temporal_bias[None, :, None]
        restored = (temporal - beta) / (gamma + epsilon ** 2) * deviation + mean
        original = restored @ readout + readout_bias

        alpha = gamma / (gamma + epsilon ** 2)
        projected = features @ (readout * alpha)
        row_sums = weight.sum(axis=1)
        mean0 = mean[:, 0] @ readout
        mean1 = mean[:, 0] @ (readout * alpha)
        scale_beta = deviation[:, 0] @ (readout * beta / (gamma + epsilon ** 2))
        scale_bias = deviation[:, 0] @ (readout / (gamma + epsilon ** 2))
        expanded = (projected @ weight.T + mean0[:, None]
                    - row_sums[None] * mean1[:, None]
                    + (row_sums[None] - 1) * scale_beta[:, None]
                    + temporal_bias[None] * scale_bias[:, None] + readout_bias)
        np.testing.assert_allclose(original, expanded, atol=1e-12, rtol=1e-12)
        cases.append(dict(cutoff=cutoff, maximum_absolute_error=float(np.abs(original - expanded).max())))
    linear = length * outputs + outputs
    mlp = length * 56 + 56 + 56 * outputs + outputs
    assert linear == 13029 and mlp == 13009
    assert linear + 2400 + 1201 == 16630
    assert mlp + 2400 + 1201 == 16610
    return dict(status='PASS_SYNTHETIC_RLINEAR_EVAL_ALGEBRA',
                shape=[2, length, channels], outputs=outputs, dtype='float64',
                cases=cases, maximum_absolute_error=max(row['maximum_absolute_error'] for row in cases),
                temporal_linear_parameters=linear, temporal_mlp_parameters=mlp,
                linear_full_parameters=16630, mlp_full_parameters=16610,
                battery_arrays_read=0, labels_read=0, optimizer_updates=0,
                torch_or_original_checkpoint_executions=0,
                scope='algebra_and_parameter_derivation_only_not_formal_model_acceptance')


if __name__ == '__main__':
    result = check()
    result['checker_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    destination = Path(__file__).with_name('RLINEAR_ALGEBRA_SYNTHETIC_QA.json')
    destination.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result))
