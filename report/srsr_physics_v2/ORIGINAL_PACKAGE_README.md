# SRSR Physics V2 pilot package

See `CODEX_IMPLEMENTATION_CONTRACT.md`. This is a new 48-feature physical
observable prototype and a matching dual-view SSM adapter, NOT trained results.

Run: `python -m pytest -q tests/` from the unpacked package root. Code under
`scripts/srsr_physics_v2/model.py` requires the existing PCSA repository and
authenticated initial PM16 checkpoints; run end-to-end smoke there.
