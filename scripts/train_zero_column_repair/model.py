"""Exact historical SummaryMLP graph; guard is a separately frozen preprocessor."""
from scripts.raw_signal_strong_baseline.model import (
    SummaryMLP, ARMS, INPUT_DIM, SHARED_DIM, RAW_DIM, METADATA_DIM,
    REGISTERED_PARAMETERS, build,
)
