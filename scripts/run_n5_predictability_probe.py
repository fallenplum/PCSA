from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    (ROOT/"results/n5_predictability/STATUS.json").write_text(json.dumps({"status":"NOT_RUN_PROTOCOL_BOUNDARY","reason":"optional ridge probe requires a fitted source-train PCA geometry; none exists under the locked complete-anchor rule","outer_test_accessed":False},indent=2)+"\n")
if __name__=="__main__": main()
