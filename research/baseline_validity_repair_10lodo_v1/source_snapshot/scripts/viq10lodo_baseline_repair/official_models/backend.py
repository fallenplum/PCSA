"""Mamba-1 operators for authenticated official class definitions.

official_ref executes the upstream PyTorch selective_scan_ref. official_cuda
uses the installed Mamba-1 CUDA selective scan and optional causal convolution.
All trainable projections, gates, transitions and initializers are upstream AST.
"""
from __future__ import annotations

import importlib
import math
from abc import ABC
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from einops import rearrange, repeat
from torch import Tensor, nn
from torch.nn import functional as F

from .source_loader import execute_definitions


def common_namespace():
    return {"__name__": "_pcsa_authenticated_official_core", "torch": torch,
            "nn": nn, "F": F, "math": math, "sqrt": math.sqrt,
            "rearrange": rearrange, "repeat": repeat, "Tensor": Tensor,
            "Optional": Optional, "Any": Any, "Tuple": Tuple, "Dict": Dict,
            "List": List, "Callable": Callable, "ABC": ABC}


@lru_cache(maxsize=4)
def backend_namespace(package, backend):
    if backend not in ("official_ref", "official_cuda"):
        raise ValueError("UNREGISTERED_OFFICIAL_BACKEND_" + backend)
    namespace = common_namespace()
    dependency_prefix = "third_party_packages/mamba/" if package == "samba-mixer" else ""
    execute_definitions(namespace, package, dependency_prefix + "mamba_ssm/ops/selective_scan_interface.py",
                        ("selective_scan_ref",))
    causal_convolution = None
    inner = None
    if backend == "official_cuda":
        try:
            operators = importlib.import_module("mamba_ssm.ops.selective_scan_interface")
        except ImportError as error:
            raise RuntimeError("OFFICIAL_CUDA_REQUIRES_MAMBA_SSM_MAMBA1_SELECTIVE_SCAN") from error
        scan = operators.selective_scan_fn
        inner = operators.mamba_inner_fn
        try:
            causal_convolution = importlib.import_module("causal_conv1d").causal_conv1d_fn
        except ImportError:
            # This is the exact upstream non-fused convolution branch. The SSM
            # still uses its Mamba-1 CUDA scan, with no architecture substitution.
            causal_convolution = None
    else:
        scan = namespace["selective_scan_ref"]
    namespace.update({"selective_scan_fn": scan, "mamba_inner_fn": inner,
                      "causal_conv1d_fn": causal_convolution,
                      "causal_conv1d_update": None, "selective_state_update": None,
                      "RMSNorm": None, "layer_norm_fn": None, "rms_norm_fn": None})
    execute_definitions(namespace, package, dependency_prefix + "mamba_ssm/modules/mamba_simple.py", ("Mamba",))

    def inner_without_output_projection(
        xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
        A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None,
        C_proj_bias=None, delta_softplus=True, checkpoint_lvl=1,
    ):
        """The official BiSamba inner operator decomposed into the same ops."""
        if A.is_complex():
            raise ValueError("REGISTERED_BISAMBA_USES_REAL_A_ONLY")
        length = xz.shape[-1]
        rank = delta_proj_weight.shape[1]
        state = A.shape[-1]
        x, z = xz.chunk(2, dim=1)
        if causal_convolution is None:
            x = F.silu(F.conv1d(x, conv1d_weight, conv1d_bias,
                               padding=conv1d_weight.shape[-1] - 1,
                               groups=x.shape[1])[..., :length])
        else:
            x = causal_convolution(x=x, weight=rearrange(conv1d_weight, "d 1 w -> d w"),
                                   bias=conv1d_bias, activation="silu")
        projected = F.linear(rearrange(x, "b d l -> (b l) d"), x_proj_weight)
        delta = delta_proj_weight @ projected[:, :rank].t()
        delta = rearrange(delta, "d (b l) -> b d l", l=length)
        if B is None:
            B = projected[:, rank:rank + state]
            if B_proj_bias is not None:
                B = B + B_proj_bias.to(dtype=B.dtype)
            B = rearrange(B, "(b l) n -> b n l", l=length).contiguous()
        if C is None:
            C = projected[:, -state:]
            if C_proj_bias is not None:
                C = C + C_proj_bias.to(dtype=C.dtype)
            C = rearrange(C, "(b l) n -> b n l", l=length).contiguous()
        return scan(x, delta, A, B, C, D, z=z, delta_bias=delta_bias,
                    delta_softplus=delta_softplus)

    namespace["mamba_inner_fn_no_out_proj"] = inner_without_output_projection
    execute_definitions(namespace, "timm-v1.0.12", "timm/layers/drop.py", ("drop_path", "DropPath"))
    return namespace
