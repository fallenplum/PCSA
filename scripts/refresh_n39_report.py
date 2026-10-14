"""Safe report refresh: retain the corrected horizon snapshot while summarizing."""
from n39_common import *
import summarize_n39, finalize_n39, check_n39_delivery


def main():
    repair = json.loads((OUT / 'SUPPLEMENTAL_METRIC_REPAIR.json').read_text())
    horizon = OUT / 'HORIZON_RESULTS.csv'
    expected = repair['corrected_artifact_sha256'][str(horizon.relative_to(ROOT))]
    assert sha(horizon) == expected, 'CORRECTED_HORIZON_SNAPSHOT_REQUIRED'
    payload = horizon.read_bytes()
    try:
        summarize_n39.main()
    finally:
        # The frozen training-era summarizer reads historical auxiliary columns.
        # Keep the independently corrected, checksum-verified report metrics.
        horizon.write_bytes(payload)
    finalize_n39.main()
    check_n39_delivery.main()


if __name__ == '__main__':
    main()
