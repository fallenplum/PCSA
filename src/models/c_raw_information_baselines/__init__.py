"""Parameter-budgeted direct MLP baselines; no data or training utilities."""

from .model import CRawInformationMLP, build_model

__all__ = ["CRawInformationMLP", "build_model"]
