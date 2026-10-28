"""Authenticate the inherited rule and its versioned implementation repair."""
from . import common as c

def verify_effective_contract(index):
    c.verify_rule_lock()
    base_sha = c.sha(c.REPORT / "OBSERVATION_RULES_V1.json")
    if index.get("version") == "OBSERVATION_SUPPORT_V1_1_PRIORITY_REPAIR":
        from .correction import verify_priority_repair
        verify_priority_repair()
        expected = c.sha(c.REPORT / "OBSERVATION_RULES_V1_1.json")
        c.require(index["rules_sha256"] == expected, "CORRECTED_RULE_INDEX_IDENTITY_CHANGED")
        correction_sha = index["scan_execution_lock_sha256"]
        c.require(correction_sha == c.sha(c.PRIVATE / "priority_v1_1/REPAIR_EXECUTION_LOCK.json"),
                  "CORRECTION_LOCK_INDEX_IDENTITY_CHANGED")
        return {"rules_sha256": expected, "implementation_correction_sha256": correction_sha}
    c.require(index["rules_sha256"] == base_sha, "UNRECOGNISED_EFFECTIVE_RULE_CONTRACT")
    return {"rules_sha256": base_sha, "implementation_correction_sha256": None}
