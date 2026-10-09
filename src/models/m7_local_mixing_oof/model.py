"""M7 uses the already audited M5 local/gate controls on a fresh source OOF."""
from src.models.m5_local_gating import M5Model as _M5Model, VARIANTS, spec

class M7Model(_M5Model):
    """A named wrapper makes M7 lineage explicit while preserving M5 graph."""
    pass
