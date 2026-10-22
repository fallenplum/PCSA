"""Matched H/auxiliary gradient-route engineering controls."""

from .model import (
    AUXILIARY_INPUT_DIM,
    BASE_INPUT_DIM,
    QUERY_COUNT,
    ROUTES,
    VIEWS,
    HAuxRouteAudit,
    build_model,
    masked_query_mse,
    route_gradients,
)

__all__ = [
    "HAuxRouteAudit", "build_model", "route_gradients", "masked_query_mse",
    "BASE_INPUT_DIM", "AUXILIARY_INPUT_DIM", "QUERY_COUNT", "ROUTES", "VIEWS",
]
