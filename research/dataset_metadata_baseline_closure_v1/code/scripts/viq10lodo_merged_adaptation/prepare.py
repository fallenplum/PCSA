import argparse

from . import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    c.v1.verify_lock()
    c.v2.verify_lock()
    rows = c.registrations()
    c.require(len(rows) == 120 and sum(row["execution_stage"] == c.v1.STAGE for row in rows) == 90
              and sum(row["execution_stage"] == c.v2.STAGE for row in rows) == 30,
              "EXACT90_V1_30_TIME_V2_MATRIX_REQUIRED")
    prefix = "scripts/viq10lodo_merged_adaptation/"
    code = {prefix + name: c.sha(c.ROOT / prefix / name) for name in ("__init__.py", "common.py", "prepare.py", "evaluate.py")}
    lock = dict(status="MERGED_90_V1_30_TIME_V2_LOCKED", registrations=rows,
                v1_lock_sha256=c.sha(c.v1.lock_path()), time_v2_lock_sha256=c.sha(c.v2.lock_path()),
                code_sha256=code, current_formal_logical_units=120, superseded_Time_V1_units=30,
                old_incomplete_Time_V1_work_counted_separately=True, target_used_for_revision_selection=False)
    if c.lock_path().is_file():
        c.require(c.read(c.lock_path()) == lock, "EXISTING_MERGED_SOURCE_LOCK_CHANGED")
    else:
        c.write(c.lock_path(), lock)
    c.verify_lock()
    print("MERGED_SOURCE_MATRIX_LOCKED", len(rows), c.sha(c.lock_path()), flush=True)


if __name__ == "__main__":
    main()
