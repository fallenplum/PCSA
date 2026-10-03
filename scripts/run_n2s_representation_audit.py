"""Re-run the locked N2S representation and initialization audit."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_n2s_architecture_screen import p0_audit  # noqa: E402


if __name__ == "__main__":
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = p0_audit(device)
    print(f"N2S representation audit: {result['status']}")
